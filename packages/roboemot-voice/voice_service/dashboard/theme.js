// Loaded before the styles, so the page never flashes in the wrong theme.
(() => {
  let theme = null;
  try { theme = localStorage.getItem("theme"); } catch { /* storage can be blocked */ }
  if (!["light", "dark", "high-contrast"].includes(theme)) {
    theme = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  document.documentElement.dataset.slTheme = theme;
})();
