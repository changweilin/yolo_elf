const form = document.querySelector("#loginForm");
const input = document.querySelector("#tokenInput");
const button = document.querySelector("#loginButton");
const errorLine = document.querySelector("#loginError");

// Only local paths, never a scheme/host, to avoid an open redirect.
function safeNext() {
  const raw = new URLSearchParams(window.location.search).get("next") || "/";
  return raw.startsWith("/") && !raw.startsWith("//") ? raw : "/";
}

function showError(message) {
  if (!errorLine) {
    return;
  }
  errorLine.textContent = message;
  errorLine.hidden = !message;
}

form?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = input?.value || "";
  if (!token) {
    return;
  }
  if (button) {
    button.disabled = true;
  }
  showError("");
  try {
    const response = await fetch("/api/login", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ token }),
    });
    if (response.ok) {
      window.location.replace(safeNext());
      return;
    }
    showError(response.status === 401 ? "權杖不正確" : "登入失敗，請再試一次");
  } catch {
    showError("無法連線到伺服器");
  } finally {
    if (button) {
      button.disabled = false;
    }
  }
});
