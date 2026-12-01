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
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        noCompress += "tflite"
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
    implementation("com.google.ai.edge.litert:litert:2.3.0")
}
