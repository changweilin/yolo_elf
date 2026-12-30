/**
 * Syncs the collapsed Topbar status pill color with the worst visible chip
 * inside `.status-popover`, and closes the popover on outside click / Escape.
 */
function initStatusPopover(popover) {
  const pill = popover.querySelector(".status-pill");
  const body = popover.querySelector(".status-popover-body");
  if (!pill || !body) {
    return;
  }

  function syncTone() {
    const chips = Array.from(body.querySelectorAll(".chip")).filter((el) => !el.hidden);
    let tone = "warn";
    if (chips.some((el) => el.classList.contains("bad"))) {
      tone = "bad";
    } else if (chips.length > 0 && chips.every((el) => el.classList.contains("good"))) {
      tone = "good";
    }
    pill.dataset.tone = tone;
  }

  const observer = new MutationObserver(syncTone);
  observer.observe(body, {
    subtree: true,
    attributes: true,
    attributeFilter: ["class", "hidden"],
  });
  syncTone();

  document.addEventListener("click", (event) => {
    if (popover.open && !popover.contains(event.target)) {
      popover.open = false;
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && popover.open) {
      popover.open = false;
    }
  });
}

for (const popover of document.querySelectorAll(".status-popover")) {
  initStatusPopover(popover);
}
