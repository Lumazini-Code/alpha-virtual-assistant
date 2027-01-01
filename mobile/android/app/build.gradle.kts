plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.alpha.mobile"
    compileSdk = 35

    defaultConfig {
        applicationId = "ai.alpha.mobile"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "0.2.0"
        // O sherpa-onnx traz .so para 4 ABIs (~38 MB cada); o aparelho é
        // arm64-v8a e o APK não precisa carregar as outras.
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildFeatures {
        buildConfig = true
    }

    // Keystore de release FORA do repo (padrão: ~/.cache/ava-android/ava-release.jks).
    // Sem a keystore o release sai sem assinatura — o build de debug não muda.
    val keystorePath = System.getenv("AVA_ANDROID_KEYSTORE")
        ?: (System.getProperty("user.home") + "/.cache/ava-android/ava-release.jks")
    val keystoreFile = file(keystorePath)
    signingConfigs {
        if (keystoreFile.exists()) {
            create("release") {
                storeFile = keystoreFile
                storePassword = System.getenv("AVA_ANDROID_STORE_PASS") ?: "ava-release-2026"
                keyAlias = System.getenv("AVA_ANDROID_KEY_ALIAS") ?: "ava"
                keyPassword = System.getenv("AVA_ANDROID_KEY_PASS") ?: "ava-release-2026"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (keystoreFile.exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // sherpa-onnx (KWS + VAD) — AAR local com as .so do arm64-v8a.
    implementation(files("libs/sherpa-onnx.aar"))
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("androidx.security:security-crypto:1.1.0-alpha06")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.biometric:biometric:1.1.0")
    testImplementation("junit:junit:4.13.2")
}
