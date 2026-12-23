# 1. Boundaries of the built-in tools and HTTP clients

Status: accepted (0.12.0)

## Context

The built-in tools act on input chosen by a model, and the HTTP clients carry credentials. Hosts rely on `ToolPolicy`,
`WebPolicy` and the configured endpoints as limits, so these must hold for unusual input too.

## Decisions

1. **A path is resolved once, and the resolved path is the one opened.** The resolver follows links one component at a
   time. If it cannot decide where a path leads, the call is refused.
2. **Provider, embedding and MCP clients never follow redirects.** A redirect is an error of its own,
   `KovaError::Redirected`, and is not retried. The host configures the final URL.
3. **Web rules are structured, not text patterns.** A `WebRule` matches scheme, host, port and path of the parsed URL.
   What a rule omits, and what a URL leaves unclear, is read to the safe side: an allow rule covers less, a deny rule more.
4. **An HTML page is checked before the HTML libraries see it.** They recurse once per nesting level, so a deep page
   ends the process, and some small pages take very much time or memory. `html_guard` parses the page first and estimates
   the work. A page over a limit is returned as plain text. Conversions run on blocking threads, one per CPU, and a call
   waits at most 20 s.

## Alternatives

- Opening files relative to directory handles would also cover changes made between check and open. It costs a
  dependency or platform-specific unsafe code, so that limit is documented instead.
- Following redirects on the same host only: still surprising behind gateways, and harder to explain than "never".
- Keeping glob patterns on parts of the URL: more flexible, but easy to write too widely.
- Converting HTML in a child process: stops any page for certain, but a library cannot count on an executable to start.
- A larger stack for the conversion: only moves the depth that overflows, and does nothing about time and memory.
- An HTML converter that does not recurse: would remove the cause of the crashes, but was not evaluated.

## Consequences

- New file tools take a `ResolvedPath` from the policy. New HTTP clients start from `http_client::builder()`.
- Endpoints that redirect must be configured with their final URL.
- The estimate depends on the versions of the HTML libraries; see "Updating the HTML libraries" in
  [contributing.md](../contributing.md).
- The estimate only grows to prevent crashes and excessive memory. For a page that is only slow, the 20 s limit is enough.
- Rules with wildcards inside a path or a host label are no longer possible.
