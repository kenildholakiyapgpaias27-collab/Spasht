// Vercel build step: point the page at the backend named in the SPASHT_API_URL environment variable.
import { writeFileSync } from "node:fs";

const url = (process.env.SPASHT_API_URL || "").trim().replace(/\/+$/, "");
if (!/^https:\/\/[A-Za-z0-9.-]+(:\d+)?$/.test(url)) {
  console.error("Set SPASHT_API_URL in Vercel (Settings → Environment Variables) to your backend, " +
                "for example https://yourname-spasht.hf.space");
  process.exit(1);
}
writeFileSync(new URL("./config.js", import.meta.url), `window.SPASHT_API_URL = ${JSON.stringify(url)};\n`);
console.log(`Spasht front end will use ${url}`);
