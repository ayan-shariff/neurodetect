/* NeuroDetect – shared front-end helpers */
(function () {
  "use strict";
  // Close the mobile nav menu after a link is tapped.
  var links = document.getElementById("navlinks");
  if (links) {
    links.querySelectorAll("a").forEach(function (a) {
      a.addEventListener("click", function () { links.classList.remove("open"); });
    });
  }
})();
