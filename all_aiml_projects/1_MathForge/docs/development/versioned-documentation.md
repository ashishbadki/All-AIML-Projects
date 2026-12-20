# Versioned documentation readiness

The current Zensical 0.1.7 configuration builds one documentation site from the checked-out source. It does not configure a version selector, and no version-navigation dependency is added because an unsupported integration would make the site fragile.

Released documentation remains reproducible today: check out an immutable release tag such as `mathforge-v1.0.0`, install the declared documentation extra, and run `zensical build --clean --strict`. The current `main` branch represents development documentation.

When simultaneous hosted versions become a release requirement, use a CI job that builds the same documented configuration from selected tags into versioned static paths (for example `/v1.0/`) and publishes a generated version index. Keep the unversioned root mapped to the supported release or development policy chosen by maintainers. Add that navigation only after verifying a supported Zensical deployment design; do not label the current site as versioned.
