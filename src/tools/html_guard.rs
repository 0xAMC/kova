//! Decides whether an HTML document is safe to hand to the HTML libraries, and
//! extracts plain text from the ones that are not.
//!
//! The Markdown converter and the readability extraction recurse once per nesting
//! level, so a deep document overflows the stack, which aborts the process. Several
//! steps also take time or memory out of proportion to the size of the document.
//! Neither can be stopped from outside once it runs, so [`is_convertible`] parses
//! the document first, keeps only the outline, and estimates the work ahead.
//! [`plain_text`] builds no tree, so nesting makes no difference to it.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::rc::Rc;
use std::time::{Duration, Instant};

use html5ever::tendril::{StrTendril, TendrilSink};
use html5ever::tokenizer::states::RawKind;
use html5ever::tokenizer::{
    BufferQueue, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer, TokenizerOpts,
};
use html5ever::tree_builder::{ElementFlags, NodeOrText, QuirksMode, TreeBuilderOpts, TreeSink};
use html5ever::{Attribute, ExpandedName, ParseOpts, QualName, parse_document};

/// Deepest nesting that is converted. Unoptimised builds overflow the 2 MiB stack
/// of a worker thread at about 470 levels.
const MAX_DEPTH: usize = 200;

/// Most work that a document may cause, in units of roughly one copied byte.
const MAX_WORK: u64 = 250_000_000;

/// Work of creating, scoring and converting one element or comment.
const NODE_WORK: u64 = 2500;

/// Markup that the converter may write around the content of an element.
const NODE_MARKUP: u64 = 32;

/// Work per byte of text at each level above it: the extraction measures the text
/// of an element again for each of its ancestors, one character at a time. The
/// levels of an ordinary page are free, or long pages of plain prose would fail.
const TEXT_WORK: u64 = 16;
const FREE_TEXT_DEPTH: usize = 12;

/// Work per byte of comparing the title of a page with one heading.
const TITLE_WORK: u64 = 4;

/// How often the extraction writes an embedded object out as HTML for each element
/// around it.
const OBJECT_WRITES: u64 = 4;

/// Work of looking at one sibling during a linear search.
const SCAN_WORK: u64 = 4;

/// Work of decoding and escaping one special character.
const ESCAPE_WORK: u64 = 400;

/// Work of an attribute. A few for each element are part of its own work.
const ATTRIBUTE_WORK: u64 = 500;
const FREE_ATTRIBUTES: usize = 8;

/// Most memory that the parsed document may need, in bytes.
const MAX_MEMORY: u64 = 100_000_000;

/// Memory of an element or comment, of one uninterrupted piece of text and of an
/// attribute. This is their share of the peak of the extraction, which holds
/// several copies of the document at once.
const NODE_MEMORY: u64 = 600;
const TEXT_MEMORY: u64 = 450;
const ATTRIBUTE_MEMORY: u64 = 90;

/// How many copies of each parse error exist at that peak. The libraries keep them
/// all with the document, most with a text of their own.
const ERROR_COPIES: u64 = 4;

/// The parser compares each attribute of a tag with all others of that tag.
const MAX_ATTRIBUTES: usize = 1000;

/// The parser can only be stopped between two chunks of input. One short tag can
/// make it repeat every open formatting element.
const CHUNK_BYTES: usize = 512;

/// Usual time limits of [`is_convertible`] and [`plain_text`].
pub(super) const PARSE_TIMEOUT: Duration = Duration::from_secs(1);
pub(super) const TEXT_TIMEOUT: Duration = Duration::from_secs(2);

/// What happens to a document that passes [`is_convertible`].
pub(super) enum Use<'a> {
    /// Readability extraction, which makes links absolute with the URL of the page.
    Extract { url: &'a str },
    /// Conversion of the whole document to Markdown or text.
    Convert,
}

/// Whether `html` can be processed within reasonable limits of stack, time and
/// memory. A document that takes longer than `limit` to parse cannot.
pub(super) fn is_convertible(html: &str, next: Use, limit: Duration) -> bool {
    let outline = read_outline(html, next, limit);
    !outline.is_refused.get() && outline.total_work().is_some_and(|work| work <= MAX_WORK)
}

/// Reads `html` up to its end or to the point where it is refused.
fn read_outline(html: &str, next: Use, limit: Duration) -> Outline {
    // Must be the setting of the parser that reads the document next: it decides
    // whether `<noscript>` holds elements or text.
    let (scripting, base) = match next {
        Use::Extract { url } => (false, url.len() as u64),
        Use::Convert => (true, 0),
    };
    let options = ParseOpts {
        tree_builder: TreeBuilderOpts {
            scripting_enabled: scripting,
            ..TreeBuilderOpts::default()
        },
        ..ParseOpts::default()
    };
    let mut parser = parse_document(Outline::new(base), options);
    let deadline = Instant::now() + limit;
    for chunk in chunks(html) {
        parser.process(StrTendril::from(chunk));
        // Parsing a deep document is slow in itself, so do not wait for the end.
        let is_refused = &parser.tokenizer.sink.sink.is_refused;
        is_refused.set(is_refused.get() || Instant::now() > deadline);
        if is_refused.get() {
            break;
        }
    }
    parser.finish()
}

fn chunks(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let (chunk, rest) = text.split_at(text.floor_char_boundary(CHUNK_BYTES));
        text = rest;
        (!chunk.is_empty()).then_some(chunk)
    })
}

/// What the estimate needs to know about an element or comment.
#[derive(Default)]
struct Node {
    parent: Option<usize>,
    /// Number of ancestors when it was inserted. Moving an ancestor can change it.
    depth: usize,
    children: Vec<usize>,
    /// The sibling before this one, unless there is text between them.
    previous: Option<usize>,
    ends_with_text: bool,
    /// Bytes of text directly inside a script, style or noscript element.
    hidden: u64,
    /// Bytes of all other text directly inside, and line breaks in it.
    text: u64,
    lines: u64,
    /// Characters to escape since the last `<` or `>`.
    unescaped: u64,
    /// Work of escaping the text and the attributes once.
    escapes: u64,
    attribute_bytes: u64,
    /// Work of creating the attributes once.
    attribute_work: u64,
}

#[derive(Clone)]
struct Handle {
    id: usize,
    /// `None` for the document and comments.
    name: Option<Rc<QualName>>,
    is_html_integration_point: bool,
}

/// Builds only the outline of a document. Node 0 is the document itself.
struct Outline {
    nodes: RefCell<Vec<Node>>,
    names: RefCell<Vec<Option<Rc<QualName>>>>,
    /// Set for good as soon as any part of the document is over a limit.
    is_refused: Cell<bool>,
    /// Work known during parsing.
    work: Cell<u64>,
    /// Memory that the document needs so far.
    memory: Cell<u64>,
    /// Length of the URL that relative links are joined to, and number of links.
    base: Cell<u64>,
    links: Cell<u64>,
    /// Bytes of metadata that can hold a title.
    metadata: Cell<u64>,
}

impl Outline {
    fn new(base: u64) -> Outline {
        Outline {
            nodes: RefCell::new(vec![Node::default()]),
            names: RefCell::new(vec![None]),
            is_refused: Cell::new(false),
            work: Cell::new(0),
            memory: Cell::new(0),
            base: Cell::new(base),
            links: Cell::new(0),
            metadata: Cell::new(0),
        }
    }

    fn charge(&self, work: u64) {
        self.work.set(self.work.get().saturating_add(work));
        if self.work.get() > MAX_WORK {
            self.is_refused.set(true);
        }
    }

    fn keep(&self, bytes: u64) {
        self.memory.update(|memory| memory.saturating_add(bytes));
        if self.memory.get() > MAX_MEMORY {
            self.is_refused.set(true);
        }
    }

    fn create(&self, name: Option<QualName>, attribute_bytes: u64) -> Handle {
        self.charge(NODE_WORK);
        self.keep(NODE_MEMORY);
        let mut nodes = self.nodes.borrow_mut();
        nodes.push(Node {
            attribute_bytes,
            ..Node::default()
        });
        let name = name.map(Rc::new);
        self.names.borrow_mut().push(name.clone());
        Handle {
            id: nodes.len() - 1,
            name,
            is_html_integration_point: false,
        }
    }

    fn is_named(&self, id: usize, names: &[&str]) -> bool {
        self.names.borrow()[id]
            .as_ref()
            .is_some_and(|name| names.contains(&&*name.local))
    }

    fn insert(&self, parent: usize, child: NodeOrText<Handle>) {
        match child {
            NodeOrText::AppendNode(child) => {
                let nodes = &mut *self.nodes.borrow_mut();
                let siblings = &mut nodes[parent];
                let last = siblings.children.last().copied();
                let previous = last.filter(|_| !siblings.ends_with_text);
                siblings.children.push(child.id);
                siblings.ends_with_text = false;
                siblings.unescaped = 0;
                nodes[child.id].parent = Some(parent);
                nodes[child.id].previous = previous;
                nodes[child.id].depth = nodes[parent].depth + 1;
                if nodes[child.id].depth >= MAX_DEPTH {
                    self.is_refused.set(true);
                }
            }
            // Removed or skipped before anything is escaped or converted, but not
            // before the title is chosen.
            NodeOrText::AppendText(text)
                if self.is_named(parent, &["script", "style", "noscript"]) =>
            {
                let hidden = &mut self.nodes.borrow_mut()[parent].hidden;
                if *hidden == 0 {
                    self.keep(TEXT_MEMORY);
                }
                *hidden += text.len() as u64;
            }
            NodeOrText::AppendText(text) => {
                let node = &mut self.nodes.borrow_mut()[parent];
                if !node.ends_with_text {
                    self.keep(TEXT_MEMORY);
                }
                node.ends_with_text = true;
                node.text += text.len() as u64;
                node.lines += text.bytes().filter(|b| *b == b'\n').count() as u64;
                let work = escape_work(&text, &mut node.unescaped);
                node.escapes += work;
                self.charge(work);
            }
        }
    }

    /// The estimate for the whole document, or `None` if it is nested too deeply.
    fn total_work(&self) -> Option<u64> {
        let nodes = self.nodes.borrow();
        let depths = depths(&nodes);
        if depths.iter().any(|depth| *depth > MAX_DEPTH) {
            return None;
        }
        self.charge(self.merge_work(&nodes));
        let joined = self.links.get().saturating_mul(self.base.get());
        self.charge(joined.saturating_mul(8));

        // From the leaves to the root, siblings in document order.
        let mut order: Vec<usize> = (0..nodes.len()).collect();
        order.sort_by_key(|id| Reverse(depths[*id]));
        self.charge(self.reopening_work(&nodes, &order));

        let mut in_cell = vec![false; nodes.len()];
        for id in order.iter().rev() {
            if let Some(parent) = nodes[*id].parent {
                in_cell[*id] = in_cell[parent] || self.is_named(parent, &["td", "th"]);
            }
        }

        let mut headings: u64 = 0;
        let mut title: u64 = 0;
        let mut sums: Vec<Sum> = Vec::new();
        sums.resize_with(nodes.len(), Sum::default);
        for id in order {
            let node = &nodes[id];
            let mut sum = std::mem::take(&mut sums[id]);
            sum.lines += node.lines + 1;
            sum.text += node.text;
            sum.hidden += node.hidden;
            sum.escapes += node.escapes;
            let own = node.text + node.attribute_bytes + NODE_MARKUP;
            sum.output = sum.output.saturating_add(own);
            if self.is_named(id, &["blockquote", "ul", "ol", "li"]) {
                // Every line gets a prefix.
                sum.output = sum.output.saturating_add(4 * sum.lines);
            }
            let is_table = self.is_named(id, &["table"]);
            if is_table && sum.has_header && !in_cell[id] {
                // Cells are padded to the width of their column, and a table
                // without rows is converted twice.
                sum.output = sum.output.max(sum.padded_table());
                sum.work = sum.work.saturating_mul(2);
            }
            sum.work = sum.work.saturating_add(sum.output);
            if depths[id] > FREE_TEXT_DEPTH {
                sum.work = sum.work.saturating_add(TEXT_WORK * sum.text);
            }

            if self.is_named(id, &["object"]) {
                let write = sum.escapes.saturating_add(sum.output);
                let writes = OBJECT_WRITES * depths[id] as u64;
                sum.work = sum.work.saturating_add(write.saturating_mul(writes));
            }
            if self.is_named(id, &["h1", "h2"]) {
                headings += 1;
            }
            if self.is_named(id, &["h1", "title"]) {
                title = title.max(sum.text + sum.hidden);
            }

            let Some(parent) = node.parent else {
                self.charge(sum.work);
                continue;
            };
            if self.is_named(id, &["td", "th"]) {
                sums[parent].cells.push(sum.output);
            } else if self.is_named(id, &["tr"]) {
                let table = (nodes[parent].parent)
                    .filter(|_| !self.is_named(parent, &["table"]))
                    .unwrap_or(parent);
                sums[table].add_row(&sum.cells);
            }
            let above = &mut sums[parent];
            above.output = above.output.saturating_add(sum.output);
            above.work = above.work.saturating_add(sum.work);
            above.text += sum.text;
            above.hidden += sum.hidden;
            above.escapes = above.escapes.saturating_add(sum.escapes);
            above.lines += sum.lines;
            above.has_header |=
                (sum.has_header && !is_table) || self.is_named(id, &["th", "thead"]);
        }
        title += self.metadata.get();
        self.charge(TITLE_WORK * headings * title);
        Some(self.work.get())
    }

    /// The parser of the converter is older than the one used here. It does not
    /// reopen closed formatting elements in front of `<svg>` and `<math>`, so it may
    /// do so for each element that comes later.
    fn reopening_work(&self, nodes: &[Node], leaves_first: &[usize]) -> u64 {
        const FORMATTING: [&str; 14] = [
            "a", "b", "big", "code", "em", "font", "i", "nobr", "s", "small", "strike", "strong",
            "tt", "u",
        ];
        let mut surrounds_foreign = vec![false; nodes.len()];
        for id in 0..nodes.len() {
            if self.is_named(id, &["svg", "math"]) {
                let mut next = nodes[id].parent;
                while let Some(id) = next.filter(|id| !surrounds_foreign[*id]) {
                    surrounds_foreign[id] = true;
                    next = nodes[id].parent;
                }
            }
        }
        let mut inherited = vec![0; nodes.len()];
        for &id in leaves_first.iter().rev() {
            inherited[id] = nodes[id].parent.map_or(0, |parent| inherited[parent]);
            if surrounds_foreign[id] && self.is_named(id, &FORMATTING) {
                inherited[id] += NODE_WORK + nodes[id].attribute_work;
            }
        }
        inherited.iter().sum()
    }

    /// The converter merges runs of equal inline elements one by one. Each time it
    /// copies the text so far and moves all later siblings.
    fn merge_work(&self, nodes: &[Node]) -> u64 {
        let names = self.names.borrow();
        let kind = |id: usize| match &*names[id].as_ref()?.local {
            "em" => Some("i"),
            "strong" => Some("b"),
            // Common elements that are never merged.
            "a" | "p" | "div" | "li" | "dt" | "dd" | "tr" | "td" | "th" | "option" | "h1"
            | "h2" | "h3" | "h4" | "h5" | "h6" => None,
            other => Some(other),
        };
        let mut runs = vec![0; nodes.len()];
        let mut work: u64 = 0;
        for (id, node) in nodes.iter().enumerate() {
            runs[id] = node.text;
            if let (Some(previous), Some(parent)) = (node.previous, node.parent)
                && node.text > 0
                && node.children.is_empty()
                && let Some(kind_of_run) = kind(id)
                && kind(previous) == Some(kind_of_run)
            {
                runs[id] += runs[previous];
                work += runs[id] / 64 + nodes[parent].children.len() as u64 / 8;
            }
        }
        work
    }
}

/// Totals of an element and everything inside it.
#[derive(Default)]
struct Sum {
    text: u64,
    hidden: u64,
    escapes: u64,
    /// Estimated size of the converted text.
    output: u64,
    lines: u64,
    work: u64,
    has_header: bool,
    /// Of a row: the size of each cell. Of a table: the widest cell per column.
    cells: Vec<u64>,
    rows: u64,
}

impl Sum {
    fn add_row(&mut self, cells: &[u64]) {
        self.rows += 1;
        if self.cells.len() < cells.len() {
            self.cells.resize(cells.len(), 0);
        }
        for (widest, cell) in self.cells.iter_mut().zip(cells) {
            *widest = (*widest).max(*cell);
        }
    }

    fn padded_table(&self) -> u64 {
        let width = self
            .cells
            .iter()
            .fold(0, |sum: u64, c| sum.saturating_add(*c));
        width.saturating_mul(self.rows)
    }
}

fn depths(nodes: &[Node]) -> Vec<usize> {
    // Zero is "not known yet".
    let mut depths = vec![0; nodes.len()];
    let mut path = Vec::new();
    for id in 0..nodes.len() {
        let mut next = Some(id);
        while let Some(id) = next.filter(|id| depths[*id] == 0) {
            path.push(id);
            next = nodes[id].parent;
        }
        let mut depth = next.map_or(0, |id| depths[id]);
        while let Some(id) = path.pop() {
            depth += 1;
            depths[id] = depth;
        }
    }
    depths
}

/// Work of escaping `text` when it is written out as HTML again. The serializer
/// searches ahead to the next angle bracket at every character it escapes.
/// `pending` is the number of such characters since the last bracket.
fn escape_work(text: &str, pending: &mut u64) -> u64 {
    let mut work = 0;
    let mut searched = 0;
    for byte in text.bytes() {
        match byte {
            b'<' | b'>' => {
                *pending = 0;
                work += ESCAPE_WORK;
            }
            // The first byte of a no-break space.
            b'&' | 0xC2 => {
                *pending += 1;
                work += ESCAPE_WORK;
            }
            _ => {}
        }
        searched += *pending;
    }
    work + searched / 16
}

impl TreeSink for Outline {
    type Handle = Handle;
    type Output = Self;
    type ElemName<'a> = ExpandedName<'a>;

    fn finish(self) -> Self {
        self
    }

    fn get_document(&self) -> Handle {
        Handle {
            id: 0,
            name: None,
            is_html_integration_point: false,
        }
    }

    fn elem_name<'a>(&'a self, target: &'a Handle) -> ExpandedName<'a> {
        const NO_NAME: ExpandedName<'static> = ExpandedName {
            ns: &html5ever::ns!(),
            local: &html5ever::local_name!(""),
        };
        target.name.as_ref().map_or(NO_NAME, |n| n.expanded())
    }

    fn create_element(
        &self,
        name: QualName,
        attributes: Vec<Attribute>,
        flags: ElementFlags,
    ) -> Handle {
        let bytes: usize = (attributes.iter())
            .map(|a| a.name.local.len() + a.value.len())
            .sum();
        // The parser can repeat an element, with its attributes, many times.
        let many = attributes.len().saturating_sub(FREE_ATTRIBUTES) as u64;
        let attribute_work = 8 * bytes as u64 + ATTRIBUTE_WORK * many;
        self.charge(attribute_work);
        self.keep(ATTRIBUTE_MEMORY * attributes.len() as u64);
        if attributes.len() > MAX_ATTRIBUTES {
            self.charge(MAX_WORK);
        }
        let mut escapes = 0;
        for attribute in &attributes {
            if self.work.get() > MAX_WORK {
                break;
            }
            let work = escape_work(&attribute.value, &mut 0);
            self.charge(work);
            escapes += work;
            let length = attribute.value.len() as u64;
            match &*attribute.name.local {
                "href" if &*name.local == "base" => self.base.update(|b| b.max(length)),
                "href" | "src" | "poster" => self.links.update(|n| n + 1),
                "srcset" => {
                    let candidates = attribute.value.split_ascii_whitespace().count();
                    self.links.update(|n| n + candidates as u64);
                }
                "content" if &*name.local == "meta" => self.metadata.update(|n| n + length),
                _ => {}
            }
        }
        let handle = self.create(Some(name), bytes as u64);
        let node = &mut self.nodes.borrow_mut()[handle.id];
        node.escapes = escapes;
        node.attribute_work = attribute_work;
        Handle {
            is_html_integration_point: flags.mathml_annotation_xml_integration_point,
            ..handle
        }
    }

    fn create_comment(&self, _text: StrTendril) -> Handle {
        self.create(None, 0)
    }

    fn create_pi(&self, _target: StrTendril, _data: StrTendril) -> Handle {
        self.create(None, 0)
    }

    fn append(&self, parent: &Handle, child: NodeOrText<Handle>) {
        self.insert(parent.id, child);
    }

    fn append_before_sibling(&self, sibling: &Handle, child: NodeOrText<Handle>) {
        let parent = self.nodes.borrow()[sibling.id].parent.unwrap_or(0);
        let siblings = self.nodes.borrow()[parent].children.len();
        self.charge(SCAN_WORK * siblings as u64);
        self.insert(parent, child);
    }

    fn append_based_on_parent_node(
        &self,
        element: &Handle,
        previous: &Handle,
        child: NodeOrText<Handle>,
    ) {
        if self.nodes.borrow()[element.id].parent.is_some() {
            self.append_before_sibling(element, child);
        } else {
            self.append(previous, child);
        }
    }

    fn remove_from_parent(&self, target: &Handle) {
        let nodes = &mut *self.nodes.borrow_mut();
        if let Some(parent) = nodes[target.id].parent.take() {
            let siblings = &mut nodes[parent].children;
            self.charge(SCAN_WORK * siblings.len() as u64);
            siblings.retain(|id| *id != target.id);
        }
    }

    fn reparent_children(&self, node: &Handle, new_parent: &Handle) {
        let nodes = &mut *self.nodes.borrow_mut();
        let from = &mut nodes[node.id];
        let children = std::mem::take(&mut from.children);
        let (text, lines) = (
            std::mem::take(&mut from.text),
            std::mem::take(&mut from.lines),
        );
        self.charge(SCAN_WORK * children.len() as u64);
        // The parser puts the new parent inside `node` right after this.
        let depth = nodes[node.id].depth + 2;
        for child in &children {
            nodes[*child].parent = Some(new_parent.id);
            nodes[*child].depth = depth;
        }
        let to = &mut nodes[new_parent.id];
        to.children.extend(children);
        to.text += text;
        to.lines += lines;
    }

    /// The converter's parser searches the whole `<select>` after each option.
    fn maybe_clone_an_option_into_selectedcontent(&self, option: &Handle) {
        let nodes = self.nodes.borrow();
        let select = std::iter::successors(nodes[option.id].parent, |id| nodes[*id].parent)
            .take(MAX_DEPTH)
            .find(|id| self.is_named(*id, &["select"]));
        if let Some(select) = select {
            self.charge(SCAN_WORK * 4 * (nodes.len() - select) as u64);
        }
    }

    fn get_template_contents(&self, target: &Handle) -> Handle {
        target.clone()
    }

    fn same_node(&self, x: &Handle, y: &Handle) -> bool {
        x.id == y.id
    }

    fn is_mathml_annotation_xml_integration_point(&self, target: &Handle) -> bool {
        target.is_html_integration_point
    }

    fn parse_error(&self, message: Cow<'static, str>) {
        let size = size_of_val(&message) + message.len();
        self.keep(ERROR_COPIES * size as u64);
    }
    fn set_quirks_mode(&self, _mode: QuirksMode) {}
    fn append_doctype_to_document(&self, _: StrTendril, _: StrTendril, _: StrTendril) {}
    fn add_attrs_if_missing(&self, _target: &Handle, attributes: Vec<Attribute>) {
        self.charge(NODE_WORK * attributes.len() as u64);
    }
}

/// The text of `html` with single spaces, without scripts and styles. `None` if
/// that takes longer than `limit`.
pub(super) fn plain_text(html: &str, limit: Duration) -> Option<String> {
    let tokenizer = Tokenizer::new(TextSink::default(), TokenizerOpts::default());
    let input = BufferQueue::default();
    let deadline = Instant::now() + limit;
    for chunk in chunks(html) {
        input.push_back(StrTendril::from(chunk));
        let _ = tokenizer.feed(&input);
        if Instant::now() > deadline {
            return None;
        }
    }
    tokenizer.end();
    let text = tokenizer.sink.text.take();
    Some(text.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[derive(Default)]
struct TextSink {
    text: RefCell<String>,
    is_hidden: Cell<bool>,
    /// Number of open `<svg>` and `<math>` elements.
    foreign: Cell<usize>,
}

impl TokenSink for TextSink {
    type Handle = ();

    fn process_token(&self, token: Token, _line: u64) -> TokenSinkResult<()> {
        match token {
            Token::CharacterTokens(text) if !self.is_hidden.get() => {
                self.text.borrow_mut().push_str(&text);
            }
            Token::TagToken(tag) => {
                self.text.borrow_mut().push(' ');
                self.is_hidden.set(false);
                let is_end = tag.kind == TagKind::EndTag;
                if matches!(&*tag.name, "svg" | "math") {
                    match (is_end, tag.self_closing) {
                        (true, _) => self.foreign.update(|n| n.saturating_sub(1)),
                        (false, false) => self.foreign.update(|n| n + 1),
                        (false, true) => {}
                    }
                }
                // Only in these can a tag close itself.
                let is_empty = tag.self_closing && self.foreign.get() > 0;
                if is_end || is_empty {
                    return TokenSinkResult::Continue;
                }
                // The content of these elements is not markup.
                let raw = match &*tag.name {
                    "script" => RawKind::ScriptData,
                    "style" | "iframe" | "noembed" | "noframes" => RawKind::Rawtext,
                    "title" | "textarea" => return TokenSinkResult::RawData(RawKind::Rcdata),
                    "xmp" => return TokenSinkResult::RawData(RawKind::Rawtext),
                    "plaintext" => return TokenSinkResult::Plaintext,
                    _ => return TokenSinkResult::Continue,
                };
                self.is_hidden.set(true);
                return TokenSinkResult::RawData(raw);
            }
            _ => {}
        }
        TokenSinkResult::Continue
    }
}

/// For tests: no result may depend on the speed of the machine.
#[cfg(test)]
pub(super) const NO_HURRY: Duration = Duration::from_secs(300);

#[cfg(test)]
mod tests {
    use super::*;

    fn converts(html: &str) -> bool {
        is_convertible(html, Use::Convert, NO_HURRY)
    }

    /// `body` with `open` before it so many times that it adds `levels` levels.
    fn nested(open: &str, levels: usize, body: &str) -> String {
        // The document, `html` and `body` are levels too.
        let times = (levels - 3) / open.matches('<').count();
        format!("<html><body>{}{body}", open.repeat(times))
    }

    #[test]
    fn nesting_is_accepted_up_to_the_limit() {
        for open in [
            "<div>",
            "<b>",
            "<blockquote>",
            "<ul><li>",
            "<table><tbody><tr><td>",
            "<section><i>",
            "<svg><g>",
        ] {
            assert!(converts(&nested(open, MAX_DEPTH, "text")), "{open}");
            let deeper = MAX_DEPTH + open.matches('<').count();
            for depth in [deeper, 1000, 10_000, 100_000] {
                assert!(!converts(&nested(open, depth, "text")), "{open} {depth}");
            }
        }
    }

    #[test]
    fn tags_that_do_not_nest_are_no_levels() {
        for tag in [
            "<p>",
            "<li>",
            "<br>",
            "<img src=a>",
            "<option>",
            "<div></div>",
        ] {
            let page = format!("<html><body>{}", format!("{tag}text ").repeat(5000));
            assert!(converts(&page), "{tag}");
        }
    }

    #[test]
    fn misnested_tags_are_counted_as_a_parser_arranges_them() {
        for unit in [
            "<a><div>",
            "<b><p></b>",
            "<i><div></i>",
            "<table><b>",
            "<table><tr><td><a><table><a>",
            "<p><b id=1><p>",
            "<svg><p>",
            "<select><option>",
        ] {
            let page = unit.repeat(40);
            let outline = parse_document(Outline::new(0), ParseOpts::default()).one(&*page);
            let counted = depths(&outline.nodes.borrow()).into_iter().max().unwrap();
            let tree = scraper::Html::parse_document(&page).tree;
            let elements = tree.nodes().filter(|n| !n.value().is_text());
            let actual = elements.map(|n| n.ancestors().count() + 1).max().unwrap();
            assert_eq!(counted, actual, "{unit}");
        }
        assert!(!converts(&"<a><div>".repeat(20_000)));
    }

    #[test]
    fn noscript_is_judged_as_the_next_parser_reads_it() {
        let deep = nested("<div>", 1000, "");
        // Elements for the extraction, text for the conversion.
        let page = format!("<noscript>{deep}</noscript>");
        assert!(converts(&page));
        assert!(!is_convertible(&page, Use::Extract { url: "" }, NO_HURRY));
        // The other way round: a comment that only one of them sees.
        let page = format!("<noscript><!--</noscript>{deep}--></noscript>");
        assert!(!converts(&page));
    }

    #[test]
    fn an_early_deep_part_stops_the_parser() {
        // Formatting elements stay open behind `</html>`, while the comment is a
        // child of the document. Every `<p>x` at the end repeats all of them.
        let mut page = "<html><body><p>".to_string();
        for i in 0..3000 {
            page += &format!("<b a{i}>");
            if i % 50 == 0 {
                page += "</html>";
                let used = (page.len() + "<!---->".len()) % CHUNK_BYTES;
                page += &format!("<!--{}-->", " ".repeat(CHUNK_BYTES - used));
            }
        }
        page += &"<p>x".repeat(5000);
        let outline = read_outline(&page, Use::Convert, NO_HURRY);
        assert!(outline.is_refused.get());
        let created = outline.nodes.borrow().len();
        assert!(created < 50_000, "{created}");
    }

    #[test]
    fn an_early_costly_part_stops_the_parser() {
        // The parser repeats the long attribute for every `<p>`.
        let long = "x".repeat(100_000);
        let page = format!("<p><b title={long}>{}", "<p>x".repeat(5000));
        let outline = read_outline(&page, Use::Convert, NO_HURRY);
        assert!(outline.is_refused.get());
        let created = outline.nodes.borrow().len();
        assert!(created < 2000, "{created}");
    }

    /// The converter has a parser of its own, which reopens formatting elements in
    /// other places.
    #[test]
    fn the_estimate_covers_the_tree_of_the_converter() {
        use htmd::{HtmlToMarkdown, Node};
        fn count(node: &Node) -> u64 {
            1 + node.children.borrow().iter().map(|n| count(n)).sum::<u64>()
        }
        let formatting: String = (0..100).map(|i| format!("<b a{i}>")).collect();
        for (what, rest) in [
            ("paragraphs", "<p>x</p>".repeat(300)),
            ("inside", format!("<svg><desc>{}", "<p>x</p>".repeat(300))),
            ("formula", format!("<math><mi>{}", "<p>x</p>".repeat(300))),
            ("after", format!("<svg></svg>{}", "<p>x</p>".repeat(300))),
            ("table", format!("<svg/><table>{}", "x<tr>".repeat(300))),
        ] {
            let page = format!("<p>{formatting}</p>{rest}");
            let tree = HtmlToMarkdown::new().html_to_tree(&page).unwrap();
            let work = read_outline(&page, Use::Convert, NO_HURRY)
                .total_work()
                .unwrap();
            let actual = NODE_WORK * count(&tree);
            assert!(work >= actual, "{what}: {work} for {actual}");
        }
    }

    /// Small or shallow documents that keep the libraries busy or fill the memory.
    #[test]
    fn documents_that_multiply_the_work_are_refused() {
        let long = "x".repeat(1_000_000);
        for (what, page) in [
            // Doubles the work at every level.
            (
                "tables without rows",
                "<table><thead></thead><caption>".repeat(60),
            ),
            (
                "wide column",
                format!("<table><tr><th>{long}{}", "<tr><td>a".repeat(20_000)),
            ),
            ("parse errors", "\0".repeat(500_000)),
            ("no-break spaces", "\u{A0}".repeat(200_000)),
            ("measured text", nested("<section>", 100, &long)),
            ("attributes", {
                let names: String = (0..5000).map(|i| format!("a{i} ")).collect();
                format!("<p {names}>")
            }),
            ("repeated attributes", {
                format!("<p><b title={long}>{}", "<p>x".repeat(1000))
            }),
            ("many repeated attributes", {
                let names: String = (0..900).map(|i| format!("a{i} ")).collect();
                format!("<p><b {names}>{}", "<p>x".repeat(2000))
            }),
            ("attributes repeated by the converter", {
                let names: String = (0..900).map(|i| format!("a{i} ")).collect();
                let open = format!("<b {names}>").repeat(3);
                format!("<p>{open}</p><svg><desc>{}", "<p>x</p>".repeat(1000))
            }),
            ("nested wide tables", {
                "<table><tr><th>a<th>b<tr><td>c<caption>".repeat(60)
            }),
            ("embedded objects", {
                format!("{}{}", "<object>".repeat(100), "\u{A0}".repeat(10_000))
            }),
            ("long title", {
                format!("<title>{long}</title>{}", "<h2>a</h2>".repeat(1000))
            }),
            ("long title in metadata", {
                let headings = "<h2>a</h2>".repeat(1000);
                format!("<meta property=og:title content={long}>{headings}")
            }),
        ] {
            assert!(!converts(&page), "{what}");
        }
    }

    /// The extraction takes the title from the first heading before it removes
    /// scripts and styles.
    #[test]
    fn hidden_text_counts_as_a_title_only_inside_a_heading() {
        let extracts = |page: &str| is_convertible(page, Use::Extract { url: "" }, NO_HURRY);
        let long = "x ".repeat(500_000);
        let headings = "<h2>a</h2>".repeat(1000);
        for tag in ["script", "style", "noscript"] {
            let hidden = format!("<{tag}>{long}</{tag}>");
            for inside in [
                format!("<h1>{hidden}</h1>{headings}"),
                format!("<h1><b>{hidden}</b></h1>{headings}"),
            ] {
                assert!(!extracts(&inside), "{tag}");
            }
            let outside = format!("<h1>a</h1>{hidden}{headings}");
            assert!(extracts(&outside), "{tag}");
            assert!(converts(&outside), "{tag}");
        }
    }

    #[test]
    fn links_are_charged_for_the_url_they_are_joined_to() {
        let links = "<a href=x>text</a> ".repeat(5000);
        let long = "x".repeat(100_000);
        let extract = |page: &str, url: &str| is_convertible(page, Use::Extract { url }, NO_HURRY);
        assert!(extract(&links, "https://example.com/a/b/"));
        assert!(!extract(&links, &long));
        assert!(!extract(&format!("<base href={long}/>{links}"), ""));
    }

    #[test]
    fn a_large_ordinary_page_is_accepted() {
        let row = "<tr><td><a href=/wiki/x title=y>name</a></td><td>1,000</td></tr>\n";
        let prose = "Some prose & more, with <b>bold</b> and <i>italic</i> words. ".repeat(10);
        let section = format!(
            "<section><h2>Title</h2><p>{prose}</p><ul><li>one<li>two</ul>\
             <table><tr><th>Name</th><th>Size</th></tr>{}</table></section>",
            row.repeat(20)
        );
        let page = nested("<div>", 15, &section.repeat(500));
        assert!(page.len() > 1_000_000);
        assert!(converts(&page));
        let url = "https://example.com/some/page";
        assert!(is_convertible(&page, Use::Extract { url }, NO_HURRY));
    }

    #[test]
    fn plain_text_has_the_words_without_markup_scripts_and_styles() {
        for (html, expected) in [
            ("<p>a &amp; b</p>\n<p>c&nbsp;d", "a & b c d"),
            ("<title>t</title><script>if (a<b) {}</script>x", "t x"),
            ("a<style>p { }</style>b<!-- c -->", "a b"),
            ("<textarea><b>raw</b></textarea>", "<b>raw</b>"),
            ("<svg><style/></svg>a", "a"),
            ("<svg><script href=x />a</svg>b", "a b"),
            ("<math><style/>a</math>b", "a b"),
            ("<svg><style>a</style>b</svg>c", "b c"),
            ("<svg><title/></svg><b>a", "a"),
            ("<svg><svg></svg><style/></svg>a", "a"),
            // Outside of these, the slash means nothing.
            ("<svg></svg><svg/><style/>a</style>b", "b"),
            ("a<iframe><p>x</p></iframe>b", "a b"),
            ("a <b title='>'>b</b> c", "a b c"),
            ("", ""),
        ] {
            assert_eq!(
                plain_text(html, NO_HURRY).as_deref(),
                Some(expected),
                "{html}"
            );
        }
    }

    #[test]
    fn plain_text_does_not_depend_on_nesting() {
        let page = nested("<div>", 100_000, "caf\u{E9} text");
        assert_eq!(plain_text(&page, NO_HURRY).unwrap(), "caf\u{E9} text");
    }

    #[test]
    fn work_ends_at_the_time_limit() {
        let page = "<p>text</p>".repeat(20_000);
        assert!(converts(&page));
        assert!(!is_convertible(&page, Use::Convert, Duration::ZERO));
        assert_eq!(plain_text(&page, Duration::ZERO), None);
    }
}
