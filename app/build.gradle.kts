plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val labAssets = layout.projectDirectory.dir("lab-assets")

android {
    namespace = "dev.edgelearning.classifier"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.edgelearning.classifier"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "dev.edgelearning.classifier.PreprocessingProbe"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        noCompress += setOf("tflite", "mp4")
    }

    sourceSets["main"].assets.srcDir(labAssets)
}

kotlin {
    jvmToolchain(17)
}

tasks.named("preBuild") {
    doLast {
        val assets = labAssets.asFile
        check(listOf("efficientnet_lite0.tflite", "labels.txt").all { assets.resolve(it).isFile }) {
            "Run python3 labs/01-first-inference/prepare_assets.py from the repository root first."
        }
    }
}

dependencies {
    implementation(project(":classifier-core"))
    implementation("androidx.activity:activity:1.13.0")
    implementation("androidx.camera:camera-camera2:1.5.3")
    implementation("androidx.camera:camera-lifecycle:1.5.3")
    implementation("androidx.camera:camera-view:1.5.3")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.mlkit:face-detection:16.1.7")
    constraints {
        implementation("androidx.fragment:fragment:1.6.2") {
            because("LiteRT transitively includes a Fragment version that predates Activity Result APIs")
        }
    }
}
