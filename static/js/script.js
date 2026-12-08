
const themeButton = document.getElementById("themeToggle");

// Restore the previously selected theme
const savedTheme = localStorage.getItem("cyberpath-theme");

if (savedTheme === "light") {
    document.body.classList.add("light-mode");
}

function updateThemeButton() {

    if (document.body.classList.contains("light-mode")) {

        themeButton.textContent = "🌙 Dark Mode";

    } else {

        themeButton.textContent = "☀️ Light Mode";

    }
}

updateThemeButton();

themeButton.addEventListener("click", function() {

    document.body.classList.toggle("light-mode");

    const selectedTheme =
        document.body.classList.contains("light-mode")
        ? "light"
        : "dark";

    localStorage.setItem(
        "cyberpath-theme",
        selectedTheme
    );

    updateThemeButton();

});
