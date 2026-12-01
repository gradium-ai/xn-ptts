//! The WebSocket plumbing both routes share: a session slot per connection, a reader that queues
//! the client's messages, a writer that sends the replies with a timeout, and cancellation when
//! the client goes away. Each route supplies its protocol as the session's body.

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Semaphore, mpsc, watch};

/// Client messages queued before reading pauses.
pub const REQUEST_QUEUE: usize = 16;
/// How long the client may stop reading replies before it is disconnected.
pub const SEND_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a session may wait for its next message before it is closed and its slot freed.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// The client's messages, the replies to send, and whether the client has gone.
pub struct Channels<R> {
    pub requests: mpsc::Receiver<Message>,
    pub replies: mpsc::Sender<R>,
    pub cancel: watch::Receiver<bool>,
}

/// Run a session over `ws` with `body`, holding one of `slots` for the whole connection, idle
/// time included: a session keeps its model state between messages. Without a free slot, answer
/// HTTP 429 before the upgrade.
pub fn accept<R, F, Fut>(
    ws: WebSocketUpgrade,
    slots: &Arc<Semaphore>,
    route: &'static str,
    reply_queue: usize,
    body: F,
) -> axum::response::Response
where
    R: serde::Serialize + Send + 'static,
    F: FnOnce(Channels<R>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<()>> + Send,
{
    use axum::response::IntoResponse;
    let Ok(permit) = slots.clone().try_acquire_owned() else {
        return (
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            "the server is busy; retry after an active WebSocket session closes",
        )
            .into_response();
    };
    ws.on_upgrade(move |socket| async move {
        if let Err(e) = serve(socket, reply_queue, body).await {
            tracing::error!(error = %e, route, "ws session terminated");
        }
        tracing::info!(route, "websocket session ended");
        drop(permit);
    })
}

/// Answer a route the server was started without: `reply`, an error in the route's protocol
/// rather than a bare HTTP status, whose body WebSocket clients typically do not show.
pub fn not_served<R: serde::Serialize + Send + 'static>(
    ws: WebSocketUpgrade,
    reply: R,
) -> axum::response::Response {
    ws.on_upgrade(move |mut socket| async move {
        use futures_util::SinkExt;
        if let Ok(json) = serde_json::to_string(&reply) {
            let send = socket.send(Message::Text(json.into()));
            let _ = tokio::time::timeout(SEND_TIMEOUT, send).await;
        }
        let _ = tokio::time::timeout(SEND_TIMEOUT, socket.close()).await;
    })
}

async fn serve<R, F, Fut>(socket: WebSocket, reply_queue: usize, body: F) -> Result<()>
where
    R: serde::Serialize + Send + 'static,
    F: FnOnce(Channels<R>) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    use futures_util::StreamExt;
    let (tx, rx) = socket.split();
    let (reply_tx, reply_rx) = mpsc::channel(reply_queue);
    let (request_tx, request_rx) = mpsc::channel(REQUEST_QUEUE);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    // Read independently so a peer Close cancels work in progress while the request queue has
    // room.
    let reader = tokio::spawn(read_requests(rx, request_tx, cancel_tx.clone()));
    let forwarder = tokio::spawn(forward_replies(tx, reply_rx, cancel_rx.clone(), SEND_TIMEOUT));
    // The body has joined any work of its own when it returns, and dropped its reply sender, so
    // after a normal end the forwarder still sends every queued reply.
    let channels = Channels { requests: request_rx, replies: reply_tx, cancel: cancel_rx };
    let outcome = body(channels).await;
    reader.abort();
    let _ = reader.await;
    let forwarded = forwarder.await?;
    drop(cancel_tx);
    outcome.and(forwarded)
}

pub async fn read_requests<S, E>(
    mut socket: S,
    requests: mpsc::Sender<Message>,
    cancel: watch::Sender<bool>,
) where
    S: futures_util::Stream<Item = std::result::Result<Message, E>> + Unpin,
{
    use futures_util::StreamExt;
    while let Some(msg) = socket.next().await {
        match msg {
            Ok(Message::Close(_)) | Err(_) => break,
            Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_)) => continue,
            Ok(msg) => {
                // A full queue pauses reading until the session catches up. A stalled socket
                // writer still times out and closes the reply channel, stopping the session.
                if requests.send(msg).await.is_err() {
                    break;
                }
            }
        }
    }
    let _ = cancel.send(true);
}

/// Resolves once the client has gone.
pub async fn cancelled(cancel: &mut watch::Receiver<bool>) {
    while !*cancel.borrow_and_update() {
        if cancel.changed().await.is_err() {
            return;
        }
    }
}

pub async fn forward_replies<S, R: serde::Serialize>(
    mut socket: S,
    mut replies: mpsc::Receiver<R>,
    mut cancel: watch::Receiver<bool>,
    timeout: Duration,
) -> Result<()>
where
    S: futures_util::Sink<Message> + Unpin,
    S::Error: std::fmt::Display,
{
    use futures_util::SinkExt;
    loop {
        let reply = tokio::select! {
            biased;
            _ = cancelled(&mut cancel) => return Ok(()),
            reply = replies.recv() => match reply {
                Some(reply) => reply,
                None => break,
            },
        };
        let json = serde_json::to_string(&reply)?;
        tokio::select! {
            biased;
            _ = cancelled(&mut cancel) => return Ok(()),
            sent = tokio::time::timeout(timeout, socket.send(Message::Text(json.into()))) => {
                match sent {
                    Ok(Ok(())) => {},
                    Ok(Err(e)) => anyhow::bail!("websocket send failed: {e}"),
                    Err(_) => anyhow::bail!("websocket client stopped reading for {} seconds", timeout.as_secs()),
                }
            }
        }
    }
    let _ = tokio::time::timeout(timeout, socket.close()).await;
    Ok(())
}
