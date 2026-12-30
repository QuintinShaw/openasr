fn normalize_env_bool(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase) {
        Some(value) if matches!(value.as_str(), "1" | "true" | "yes" | "on") => Some(true),
        Some(value) if matches!(value.as_str(), "0" | "false" | "no" | "off" | "none") => {
            Some(false)
        }
        _ => None,
    }
}

pub(crate) fn env_var_truthy(var_name: &str) -> bool {
    normalize_env_bool(std::env::var(var_name).ok().as_deref()) == Some(true)
}
