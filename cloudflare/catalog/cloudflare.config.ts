import { bindings, defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "openasr-catalog",
		compatibilityDate: "2026-06-06",
		compatibilityFlags: [
			"nodejs_compat",
		],
		entrypoint: "src/index.js",
		observability: {
			enabled: true,
			headSamplingRate: 1,
		},
		assets: {
			runWorkerFirst: true,
		},
		domains: [
			"catalog.openasr.org",
		],
		env: {
			ASSETS: bindings.assets(),
		},
	},
});
