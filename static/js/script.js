(function () {
  const form = document.getElementById("careerForm");
  const errorBox = document.getElementById("formError");

  if (!form) return;

  form.addEventListener("submit", function (event) {
    if (errorBox) errorBox.textContent = "";

    const inputs = form.querySelectorAll("input[type='number']");
    for (const input of inputs) {
      const value = Number(input.value);

      if (!Number.isFinite(value)) {
        event.preventDefault();
        if (errorBox) errorBox.textContent = "Please fill all fields with numeric values.";
        input.focus();
        return;
      }

      if (value < 0 || value > 100) {
        event.preventDefault();
        if (errorBox) errorBox.textContent = "Each field must be between 0 and 100.";
        input.focus();
        return;
      }
    }
  });
})();