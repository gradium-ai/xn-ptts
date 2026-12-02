// The two engine apps, built together: `./gradlew :tts-engine:assembleDebug` from android/.
pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "phonon-android"
include(":tts-engine", ":stt-engine")
