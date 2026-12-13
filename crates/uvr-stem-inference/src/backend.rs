//! Provider (device) detection for ONNX Runtime.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceKind {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderInfo {
    pub kind: DeviceKind,
    pub name: String,
    pub available: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderSelectionStatus {
    Selected,
    Fallback,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderStatus {
    pub requested: DeviceKind,
    pub active: DeviceKind,
    pub fallback_enabled: bool,
    pub fallback_used: bool,
    pub status: ProviderSelectionStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ProviderPolicy {
    pub requested: DeviceKind,
    pub allow_cpu_fallback: bool,
}

impl ProviderPolicy {
    pub fn resolve(self) -> std::result::Result<ProviderStatus, String> {
        match self.requested {
            DeviceKind::Cpu => Ok(ProviderStatus {
                requested: DeviceKind::Cpu,
                active: DeviceKind::Cpu,
                fallback_enabled: self.allow_cpu_fallback,
                fallback_used: false,
                status: ProviderSelectionStatus::Selected,
                detail: "CPUExecutionProvider selected explicitly".into(),
            }),
            DeviceKind::Cuda => {
                let provider = detect_providers()
                    .into_iter()
                    .find(|provider| provider.kind == DeviceKind::Cuda);
                if let Some(provider) = provider {
                    if provider.available {
                        return Ok(ProviderStatus {
                            requested: DeviceKind::Cuda,
                            active: DeviceKind::Cuda,
                            fallback_enabled: self.allow_cpu_fallback,
                            fallback_used: false,
                            status: ProviderSelectionStatus::Selected,
                            detail: provider.detail,
                        });
                    }
                    if self.allow_cpu_fallback {
                        return Ok(ProviderStatus {
                            requested: DeviceKind::Cuda,
                            active: DeviceKind::Cpu,
                            fallback_enabled: true,
                            fallback_used: true,
                            status: ProviderSelectionStatus::Fallback,
                            detail: format!(
                                "CUDA unavailable ({}); using CPU fallback",
                                provider.detail
                            ),
                        });
                    }
                    return Err(format!(
                        "CUDA requested but unavailable: {}",
                        provider.detail
                    ));
                }
                if self.allow_cpu_fallback {
                    Ok(ProviderStatus {
                        requested: DeviceKind::Cuda,
                        active: DeviceKind::Cpu,
                        fallback_enabled: true,
                        fallback_used: true,
                        status: ProviderSelectionStatus::Fallback,
                        detail: "CUDA provider not present; using CPU fallback".into(),
                    })
                } else {
                    Err("CUDA requested but no CUDA provider is available".into())
                }
            }
        }
    }
}

/// Probe which execution providers this build can actually register.
/// This is a compile-time + runtime capability report, not a simulation:
/// CUDA provider availability depends on the ort build features and on
/// CUDA/cuDNN libraries being present at runtime.
pub fn detect_providers() -> Vec<ProviderInfo> {
    let mut out = Vec::new();

    // CPU is always available in the default ort build.
    out.push(ProviderInfo {
        kind: DeviceKind::Cpu,
        name: "CPUExecutionProvider".into(),
        available: true,
        detail: format!(
            "{} threads",
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        ),
    });

    // CUDA: only if compiled with the cuda feature AND runtime libs load.
    #[cfg(feature = "cuda")]
    {
        let cuda_ok = check_cuda_runtime();
        out.push(ProviderInfo {
            kind: DeviceKind::Cuda,
            name: "CUDAExecutionProvider".into(),
            available: cuda_ok,
            detail: if cuda_ok {
                "CUDA EP compiled and runtime libraries detected".into()
            } else {
                "CUDA EP compiled but runtime libraries missing/failed to load".into()
            },
        });
    }
    #[cfg(not(feature = "cuda"))]
    {
        out.push(ProviderInfo {
            kind: DeviceKind::Cuda,
            name: "CUDAExecutionProvider".into(),
            available: false,
            detail: "built without cuda feature (CPU-only binary)".into(),
        });
    }

    out
}

#[cfg(feature = "cuda")]
fn check_cuda_runtime() -> bool {
    // Try loading the CUDA driver library; if absent, CUDA EP cannot work.
    // (cudart/cublas/cudnn are checked by ORT itself when the EP registers;
    //  here we do a cheap pre-check so the UI can report honestly.)
    unsafe {
        let lib = libloading::Library::new("libcudart.so.12");
        lib.is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_provider_is_always_available_as_fallback() {
        let providers = detect_providers();
        let cpu = providers
            .iter()
            .find(|provider| provider.kind == DeviceKind::Cpu)
            .expect("CPU provider should always be reported");

        assert!(cpu.available);
        assert_eq!(cpu.name, "CPUExecutionProvider");
    }

    #[test]
    fn cpu_policy_is_explicit_and_never_claims_fallback() {
        let status = ProviderPolicy {
            requested: DeviceKind::Cpu,
            allow_cpu_fallback: true,
        }
        .resolve()
        .expect("CPU policy should resolve");

        assert_eq!(status.active, DeviceKind::Cpu);
        assert!(!status.fallback_used);
        assert_eq!(status.status, ProviderSelectionStatus::Selected);
    }

    #[test]
    fn cuda_policy_respects_disabled_fallback() {
        let provider = detect_providers()
            .into_iter()
            .find(|provider| provider.kind == DeviceKind::Cuda);
        if provider.is_some_and(|provider| !provider.available) {
            let resolved = ProviderPolicy {
                requested: DeviceKind::Cuda,
                allow_cpu_fallback: false,
            }
            .resolve();
            assert!(resolved.is_err());
        }
    }
}
