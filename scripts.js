// Set current year in footer
document.getElementById("year").textContent = new Date().getFullYear();

// Dark / Light mode toggle with saved preference
const themeBtn = document.getElementById("theme-toggle");
const savedTheme = localStorage.getItem("theme");

if (savedTheme === "dark") {
  document.body.classList.add("dark");
  themeBtn.textContent = "☀️";
}

themeBtn.addEventListener("click", () => {
  const isDark = document.body.classList.toggle("dark");
  themeBtn.textContent = isDark ? "☀️" : "🌙";
  localStorage.setItem("theme", isDark ? "dark" : "light");
});

// Copy email button
const copyBtn = document.getElementById("copy-email");
const statusMsg = document.getElementById("copy-status");

copyBtn.addEventListener("click", async () => {
  const email = copyBtn.getAttribute("data-email");
  try {
    await navigator.clipboard.writeText(email);
    statusMsg.textContent = `Copied ${email} to clipboard!`;
  } catch {
    statusMsg.textContent = `Email: ${email}`;
  }
  setTimeout(() => (statusMsg.textContent = ""), 3000);
});

const API_URL = "https://object-detection-website-2791.onrender.com";
document.getElementById("detect-btn").addEventListener("click", async () => {
  const fileInput = document.getElementById("image-input");
  const output = document.getElementById("result-output");

  if (!fileInput.files.length) {
    output.textContent = "Please select an image first.";
    return;
  }

  output.textContent = "Running model...";
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch(API_URL, { method: "POST", body: formData });
    const data = await res.json();
    output.textContent = JSON.stringify(data.detections, null, 2);
  } catch (err) {
    output.textContent = "Server is offline right now. Start FastAPI + Cloudflare Tunnel to test.";
  }
});

