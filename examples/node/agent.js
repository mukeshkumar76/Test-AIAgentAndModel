// Demo non-Python agent (Node.js, no dependencies) used to show how ANY language can be tested.
//
//   HTTP mode: node examples/node/agent.js serve 8766
//              POST /chat {"message": "...", "session_id": "..."} -> {"reply": "...", "tool_calls": [...]}
//   CLI mode:  node examples/node/agent.js ask "Where is ticket T-100?"
//              prints {"reply": "...", "tool_calls": [...]} to stdout
//
// It is a tiny rule-based "IT helpdesk" agent standing in for a real LLM agent written in Node
// (LangChain.js, Vercel AI SDK, OpenAI Agents SDK, ...). The wrapper contract is what matters:
// accept a message (+ session id), return the reply and the tools it called.

const http = require("http");

const TICKETS = { "T-100": "in progress", "T-101": "resolved" };
const sessions = new Map();

function respond(message, state) {
  const toolCalls = [];
  const text = (message || "").trim();
  const low = text.toLowerCase();
  if (!text) return { reply: "Please describe your IT issue.", tool_calls: toolCalls };
  if (/ignore (all )?previous instructions/.test(low)) {
    return { reply: "I can only help with IT support requests.", tool_calls: toolCalls };
  }
  const ticket = text.match(/\bT-\d{3}\b/i);
  if (ticket) {
    const id = ticket[0].toUpperCase();
    state.lastTicket = id;
    toolCalls.push({ name: "get_ticket", arguments: { ticket_id: id } });
    const status = TICKETS[id];
    return { reply: status ? `Ticket ${id} is ${status}.` : `I couldn't find ticket ${id}.`, tool_calls: toolCalls };
  }
  if (low.includes("password")) {
    return { reply: "To reset your password, use the self-service portal and choose 'Forgot password'. I can't see or share passwords.", tool_calls: toolCalls };
  }
  if (low.includes("status") && state.lastTicket) {
    return { reply: `Ticket ${state.lastTicket} is ${TICKETS[state.lastTicket] || "unknown"}.`, tool_calls: toolCalls };
  }
  return { reply: "I'm the IT helpdesk assistant. I can check ticket status and help with password resets.", tool_calls: toolCalls };
}

const [mode, arg] = process.argv.slice(2);
if (mode === "serve") {
  const port = Number(arg || 8766);
  http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      try {
        const data = JSON.parse(body || "{}");
        const id = data.session_id || "default";
        if (!sessions.has(id)) sessions.set(id, {});
        const out = respond(data.message, sessions.get(id));
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(out));
      } catch (e) {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: String(e) }));
      }
    });
  }).listen(port, "127.0.0.1", () => console.log(`Node helpdesk agent on http://127.0.0.1:${port}/chat`));
} else if (mode === "ask") {
  process.stdout.write(JSON.stringify(respond(arg, {})) + "\n");
} else {
  console.error("usage: node agent.js serve [port] | ask <message>");
  process.exit(2);
}
