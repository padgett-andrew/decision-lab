/** Cloudflare Workers (`workerd`) root entrypoint for `@apadgett/decision-engine`. */

import { initDecisionEngine } from "./planning/workerd.js";

export { initDecisionEngine };
export * from "./root-runtime.js";
