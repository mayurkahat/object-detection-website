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


