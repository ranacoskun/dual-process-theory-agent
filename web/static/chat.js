// Tutor chat: sends the student's message, shows the dialogue, renders Markdown + LaTeX ($...$, $$...$$).
(function () {
  const box = document.getElementById("messages");
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-text");
  const note = document.getElementById("chat-note");
  const button = form.querySelector("button");

  // Protect math from the Markdown parser, then render it with KaTeX.
  function render(text) {
    const math = [];
    const keep = (m, display) => { math.push([m, display]); return "%%MATH" + (math.length - 1) + "%%"; };
    let s = text
      .replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => keep(m, true))
      .replace(/\\\[([\s\S]+?)\\\]/g, (_, m) => keep(m, true))
      .replace(/\\\(([\s\S]+?)\\\)/g, (_, m) => keep(m, false))
      .replace(/\$([^$\n]+?)\$/g, (_, m) => keep(m, false));
    let html = window.marked ? marked.parse(s) : s;
    return html.replace(/%%MATH(\d+)%%/g, (_, i) => {
      const [m, display] = math[+i];
      try { return katex.renderToString(m, { displayMode: display, throwOnError: false }); }
      catch (e) { return m; }
    });
  }

  function bubble(role, text) {
    const div = document.createElement("div");
    div.className = "msg " + role;
    if (role === "tutor") div.innerHTML = render(text); else div.textContent = text;
    return div;
  }

  function show(dialogue) {
    box.replaceChildren(...dialogue.map(m => bubble(m.role, m.text)));
    box.scrollTop = box.scrollHeight;
  }

  function setStatus(status) {
    const done = status !== "in progress";
    input.disabled = button.disabled = done;
    note.textContent = done ? "The tutoring session has ended. Look at your answer again and resubmit it." : "";
  }

  async function send(e) {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    button.disabled = input.disabled = true;
    box.append(bubble("student", text));
    const wait = bubble("tutor", "The tutor is thinking…");
    wait.classList.add("thinking");
    box.append(wait);
    box.scrollTop = box.scrollHeight;
    try {
      const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
                                           body: JSON.stringify({ text }) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Something went wrong.");
      show(data.dialogue);
      setStatus(data.status);
    } catch (err) {
      wait.remove();
      input.value = text;
      note.textContent = err.message;
      button.disabled = input.disabled = false;
    }
    if (!input.disabled) input.focus();
  }

  // initial render of the messages the server put in the page
  box.querySelectorAll("[data-md]").forEach(el => {
    if (el.classList.contains("tutor")) el.innerHTML = render(el.textContent);
  });
  box.scrollTop = box.scrollHeight;
  setStatus(document.getElementById("chat").dataset.status);
  form.addEventListener("submit", send);
  input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) send(e); });
})();
