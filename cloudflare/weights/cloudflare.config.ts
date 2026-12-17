import { bindings, defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "openasr-weights",
		compatibilityDate: "2026-06-06",
		compatibilityFlags: [
			"nodejs_compat",
		],
		entrypoint: "src/index.js",
		observability: {
			enabled: true,
			headSamplingRate: 1,
		},
		domains: [
			"weights.openasr.org",
		],
		env: {
			BUILD_COMMIT: bindings.text(process.env.BUILD_COMMIT ?? "local-dev"),
		},
	},
});
