import com.android.build.gradle.tasks.BundleAar

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}
val sdk = providers.environmentVariable("QAIRT_ROOT").orNull
android {
    namespace = "ai.gradium.graphon"
    compileSdk = 36
    ndkVersion = "29.0.14206865"
    defaultConfig {
        minSdk = 31
        ndk { abiFilters += "arm64-v8a" }
        consumerProguardFiles("consumer-rules.pro")
        externalNativeBuild { cmake {
            arguments += listOf("-DQAIRT_ROOT=$sdk", "-DANDROID_STL=c++_static")
            targets += "graphon_qnn"
        } }
    }
    if (sdk != null) externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.31.6" } }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    testOptions { unitTests {
        isReturnDefaultValues = true
        // Where NativeTest finds the JNI layer built for this machine (qnn/runner/tests).
        all { test ->
            providers.environmentVariable("GRAPHON_JNI_DIR").orNull?.let { test.systemProperty("java.library.path", it) }
        }
    } }
}
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
// The unit tests need no QAIRT SDK, but a library without its native code is of no use.
if (sdk == null) tasks.withType<BundleAar>().configureEach {
    doFirst { error("Set QAIRT_ROOT to the QAIRT 2.51.0 SDK used to compile the model") }
}
dependencies {
    implementation("com.qualcomm.qti:qnn-runtime:2.51.0")
    testImplementation("junit:junit:4.13.2")
}
