const btn = document.getElementById("showBtn");
const results = document.getElementById("results");

btn.addEventListener("click", () => {
    results.classList.add("show");
});