plugins {
    id("org.jetbrains.kotlin.multiplatform")
}

kotlin {
    jvmToolchain(17)
    jvm()

    val iosTargets = listOf(iosX64(), iosSimulatorArm64(), iosArm64())
    for (target in iosTargets) {
        target.binaries.framework {
            baseName = "ClassifierCore"
            isStatic = true
        }
    }
}
