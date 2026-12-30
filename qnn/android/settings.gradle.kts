pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        providers.gradleProperty("pttsRepository").orNull?.let { maven { url = uri(it) } }
        google(); mavenCentral()
    }
}
rootProject.name = "ptts-android"
// Graphon is not released: -PgraphonQnn=true builds its library, in place of Phonon's.
if (providers.gradleProperty("graphonQnn").orNull == "true") include(":graphon") else include(":ptts", ":smoke")
