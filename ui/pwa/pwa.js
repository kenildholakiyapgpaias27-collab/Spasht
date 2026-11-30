// Registers the service worker and shows an "Install app" button when the browser offers installation.
(() => {
  if (window.__spashtPwa) return;
  window.__spashtPwa = true;

  if ("serviceWorker" in navigator && window.isSecureContext) {
    navigator.serviceWorker.register("/sw.js", { scope: "/" })
      .catch((err) => console.warn("Spasht: offline support is unavailable.", err));
  }

  let prompt = null;
  const button = () => document.getElementById("sp-install");
  const refresh = () => { const b = button(); if (b) b.hidden = !prompt; };

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    prompt = event;
    refresh();
  });
  window.addEventListener("appinstalled", () => { prompt = null; refresh(); });

  document.addEventListener("click", async (event) => {
    if (!prompt || !(event.target instanceof Element) || !event.target.closest("#sp-install")) return;
    const asked = prompt;
    prompt = null;
    refresh();
    await asked.prompt();
  });

  // Gradio draws the page after this script runs, so wait for the button to appear.
  const observer = new MutationObserver(() => {
    if (button()) { refresh(); observer.disconnect(); }
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });
})();
