//! Minimal blocking HTTPS helpers on ureq (same TLS stack as the speech
//! model downloader: rustls + platform verifier, no unsafe).

use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "net")]
pub fn agent(timeout: Duration) -> ureq::Agent {
    let provider = Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_global(Some(timeout))
        .build()
        .into()
}
