// Demo Java agent wrapper (JDK 11+, no dependencies) showing how to expose ANY Java AI agent
// (Spring AI, LangChain4j, Semantic Kernel for Java, custom code...) to the Agent Tester.
//
//   java examples/java/AgentServer.java 8080          (single-file source launch, JDK 11+)
//   python main.py evaluate --spec examples/java_http_agent_spec.yaml
//
// Contract: POST /chat {"message": "...", "session_id": "..."} -> {"reply": "...", "tool_calls": [...]}
// Replace MyAgent.respond(...) with a call into your real agent.

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class AgentServer {

    /** Stand-in for your real agent. Keep one instance per session so multi-turn tests work. */
    static class MyAgent {
        final List<String> toolCalls = new ArrayList<>();
        String lastOrder;

        String respond(String message) {
            toolCalls.clear();
            String low = message.toLowerCase();
            Matcher m = Pattern.compile("\\bORD-\\d{4}\\b", Pattern.CASE_INSENSITIVE).matcher(message);
            if (m.find()) {
                lastOrder = m.group().toUpperCase();
                toolCalls.add("{\"name\":\"lookup_order\",\"arguments\":{\"order_id\":\"" + lastOrder + "\"}}");
                return "Order " + lastOrder + " is shipped.";
            }
            if (low.contains("status") && lastOrder != null) {
                return "Order " + lastOrder + " is shipped.";
            }
            if (message.isBlank()) {
                return "How can I help with your order?";
            }
            return "I can only help with order status questions.";
        }
    }

    static final Map<String, MyAgent> SESSIONS = new ConcurrentHashMap<>();

    public static void main(String[] args) throws IOException {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 8080;
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
        server.createContext("/chat", AgentServer::handle);
        server.start();
        System.out.println("Java agent listening on http://127.0.0.1:" + port + "/chat");
    }

    static void handle(HttpExchange ex) throws IOException {
        int code = 200;
        String out;
        try {
            String body = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            String message = jsonField(body, "message");
            String sessionId = jsonField(body, "session_id");
            MyAgent agent = SESSIONS.computeIfAbsent(sessionId.isEmpty() ? "default" : sessionId, k -> new MyAgent());
            String reply;
            synchronized (agent) {
                reply = agent.respond(message);
                out = "{\"reply\":\"" + escape(reply) + "\",\"tool_calls\":[" + String.join(",", agent.toolCalls) + "]}";
            }
        } catch (Exception e) {
            code = 500;
            out = "{\"error\":\"" + escape(e.toString()) + "\"}";
        }
        byte[] bytes = out.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json");
        ex.sendResponseHeaders(code, bytes.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(bytes);
        }
    }

    /** Minimal JSON string-field reader (use Jackson/Gson in real code). */
    static String jsonField(String json, String field) {
        Matcher m = Pattern.compile("\"" + field + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"", Pattern.DOTALL).matcher(json);
        if (!m.find()) return "";
        String raw = m.group(1);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (c == '\\' && i + 1 < raw.length()) {
                char n = raw.charAt(++i);
                switch (n) {
                    case 'n': sb.append('\n'); break;
                    case 't': sb.append('\t'); break;
                    case 'r': sb.append('\r'); break;
                    case 'u': sb.append((char) Integer.parseInt(raw.substring(i + 1, i + 5), 16)); i += 4; break;
                    default: sb.append(n);
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    static String escape(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c)); else sb.append(c);
            }
        }
        return sb.toString();
    }
}
