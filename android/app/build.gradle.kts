plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.phonetopc.stream"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.phonetopc.stream"
        minSdk = 26          // CONTROL_AE_TARGET_FPS_RANGE on Camera2Interop needs API 26+
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        debug {
            // Android does not optimise the code of debuggable apps: encoding a frame took
            // 35 ms instead of a few. Turn on only to attach a debugger.
            isDebuggable = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    // Names and pictures of the traffic signs: one copy for the PC and the phone.
    sourceSets["main"].assets.srcDir("../../server/signs")

    packaging {
        // 16 KB page-size compliance (Android 15+ can use 16 KB pages): keep the
        // native libs aligned via the AGP default (uncompressed + aligned). The
        // property below additionally applies 16 KB zip alignment to every .so.
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
        jniLibs.useLegacyPackaging = false
    }
}

dependencies {
    // CameraX 1.4.x: 16 KB page-size compliant native libs (Android 15+ shows a
    // compatibility warning with 1.3.x and may refuse to load them on some
    // devices). Camera2Interop capture-request keys and the analysis strategies
    // used here are unchanged in 1.4.
    val camerax = "1.4.2"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("androidx.camera:camera-video:$camerax")
    implementation("androidx.camera:camera-effects:$camerax")     // boxes into the video

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("com.google.android.material:material:1.12.0")
}
