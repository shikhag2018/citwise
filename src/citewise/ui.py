"""The web page at /ui. It calls the same service as POST /ask."""

import math
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import gradio as gr
from sqlalchemy.exc import SQLAlchemyError

from citewise.llm.answer import Answer, answer_question
from citewise.llm.clarify import Message
from citewise.llm.client import LLMError
from citewise.prompts.answer_prompt import format_pages

TITLE = "## CiteWise \nEU banking law, with the Article and page"
NOTICE = (
    "Demo, not legal advice. These are the original versions of the laws: some may have changed "
    "since, and some may not apply yet. Always check the source. "
    "Law texts: EUR-Lex, © European Union."
)

EXAMPLES = [
    "What is PSD2?",
    "How much of my savings is protected if my bank fails?",
    "As an Indian, can i open a bank account in EU ?",
    "When must a payment service provider apply strong customer authentication?",
    "What is insider dealing?",
]


def plain(text: str) -> str:
    """Stop signs like * or | in the law from being read as formatting."""
    return re.sub(r"([\\`*_\[\]|<>#~])", r"\\\1", text)


def show_links(answer: Answer) -> str:
    """A short list under the answer: law, Article, page and a link to the official text."""
    lines = []
    for number, hit in answer.sources.items():
        label = plain(f"[{number}] {hit.short_name}, {hit.heading}, {format_pages(hit)}")
        pdf = f" · [Read the full law]({hit.pdf_url})" if hit.pdf_url else ""
        official = f" · [EUR-Lex]({hit.url})" if hit.url else ""
        lines.append(f"- {label}{pdf}{official}")
    return "\n".join(lines)


def show_sources(answer: Answer) -> str:
    """The words of the law, so the visitor can check the answer (Markdown)."""
    parts = []
    for number, hit in answer.sources.items():
        # A ">" on every line, also the empty ones, keeps the whole passage in one quote.
        quoted = plain(hit.text).replace("\n", "\n> ")
        label = plain(f"{hit.short_name} ({hit.title}), {hit.heading}, {format_pages(hit)}")
        parts.append(f"**[{number}] {label}**\n\n> {quoted}")
    return "\n\n".join(parts)


def bubble(role: str, text: str) -> dict:
    """One message in the chat. "user" is shown on the right, "assistant" on the left."""
    return {"role": role, "content": text}


def answer_bubbles(message: str, answer: Answer) -> list[dict]:
    text = answer.text
    # If we filled in something from the chat, show it, so the visitor can correct us.
    if answer.question and answer.question != message:
        text = f"*I understood: {plain(answer.question)}*\n\n{text}"
    if answer.sources:
        text += "\n\n**Sources**\n\n" + show_links(answer)
    bubbles = [bubble("assistant", text)]
    if answer.sources:
        # A title makes it a box that opens on click; "done" means closed at first.
        box = {"title": "Read the passages used", "status": "done"}
        bubbles.append(bubble("assistant", show_sources(answer)) | {"metadata": box})
    return bubbles


@dataclass
class Chat:
    """One chat in the list on the left."""

    id: int
    title: str = "New chat"
    bubbles: list[dict] = field(default_factory=list)  # what the visitor sees
    memory: list[Message] = field(default_factory=list)  # what the AI gets to read


class Session:
    """All chats of one visitor. Gone when they reload the page.

    We always change this same object, never a copy. So a visitor can open another chat
    while we are still answering in the first one, and nothing gets lost.
    """

    def __init__(self) -> None:
        self.chats = [Chat(id=1)]
        self.open_id = 1

    def find(self, chat_id: int) -> Chat:
        return next(chat for chat in self.chats if chat.id == chat_id)

    def start_new(self) -> None:
        empty = next((chat for chat in self.chats if not chat.bubbles), None)
        if empty is None:
            empty = Chat(id=max(chat.id for chat in self.chats) + 1)
            self.chats.insert(0, empty)  # the newest chat on top
        self.open_id = empty.id


def update_page(session: Session, message_box: object) -> tuple:
    """The new values for: message box, open chat, list of chats."""
    choices = [(chat.title, chat.id) for chat in session.chats]
    return (
        message_box,
        session.find(session.open_id).bubbles,
        gr.update(choices=choices, value=session.open_id),
    )


async def send(message: str, session: Session) -> AsyncIterator[tuple]:
    """Runs for every message. Every "yield" updates the page."""
    message = message.strip()[:500]
    if not message:
        yield update_page(session, "")
        return

    chat = session.find(session.open_id)  # stays the same, also if the visitor opens another
    if not chat.bubbles:
        chat.title = message if len(message) <= 38 else message[:36].rstrip() + "..."
    # Show the visitor's message at once, and that we are working on it.
    waiting = bubble("assistant", "*Looking it up...*")
    chat.bubbles = [*chat.bubbles, bubble("user", plain(message)), waiting]
    yield update_page(session, "")

    try:
        answer = await answer_question(message, history=chat.memory)
    except LLMError as error:
        print(f"AI error: {error}")  # the real reason, only for us
        minutes = math.ceil(error.rest / 60)
        when = "in a minute" if minutes <= 1 else f"in about {minutes} minutes"
        problem = f"All our AI models are busy. Please send your message again {when}."
        new = [bubble("assistant", problem)]  # a failed message is not remembered
    except (SQLAlchemyError, OSError) as error:
        print(f"Database error: {error}")
        new = [bubble("assistant", "The search is not available right now.")]
    else:
        new = answer_bubbles(message, answer)
        chat.memory = [
            *chat.memory,
            Message("visitor", message),
            Message(
                "assistant",
                answer.text,
                asks_back=answer.needs_details,
                question=answer.question,
            ),
        ]
    chat.bubbles = [*chat.bubbles[:-1], *new]  # replace "Looking it up..."
    # gr.skip() = leave the message box alone: the visitor may already be typing again.
    yield update_page(session, gr.skip())


async def send_example(session: Session, event: gr.SelectData) -> AsyncIterator[tuple]:
    """Runs when the visitor clicks an example question in an empty chat."""
    async for update in send(event.value["text"], session):
        yield update


def new_chat(session: Session) -> tuple:
    session.start_new()
    return update_page(session, "")


def open_chat(chat_id: int, session: Session) -> tuple:
    session.open_id = chat_id
    return update_page(session, "")


# The page has two parts, side by side and as high as the window: #side and #main.
# "!important" = stronger than the widths and borders Gradio puts on the elements itself.
CSS = """
.gradio-container, .gradio-container > .main, .gradio-container .wrap.fillable {
  max-width: 100% !important; padding: 0 !important; margin: 0 !important; }
#app { position: relative; height: 100dvh; gap: 0; flex-wrap: nowrap; background: #ffffff; }

#side { flex: 0 0 340px !important; min-width: 0 !important; height: 100dvh; padding: 16px 12px;
  gap: 12px; background: #ffffff; border-right: 1px solid #d1d7db; overflow-y: auto; }
#side, #side * { color: #111b21; }
#new-chat { background: #00a884; border: none; }
#new-chat, #new-chat * { color: #ffffff; }
#chats, #chats .wrap { background: transparent; border-width: 0 !important; padding: 0; gap: 2px; }
#chats .wrap { display: flex; flex-direction: column; }
#chats label { width: 100%; padding: 14px 12px; border: none; border-radius: 8px;
  background: transparent; box-shadow: none; cursor: pointer; }
#chats label:hover { background: #f5f6f6; }
#chats label.selected { background: #e9edef; }
#chats input { display: none; }
#chats label span { margin: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

#main { flex: 1 1 0 !important; min-width: 0 !important; height: 100dvh; gap: 0;
  background: #efeae2; }
#chat { flex: 1 1 0 !important; height: auto !important; min-height: 0; border-width: 0 !important;
  border-radius: 0;
  background: #efeae2; }
/* Gradio's own bin only empties the screen, not our memory, so we hide it. */
#chat .top-panel { display: none; }
#chat .bot, #chat .user { max-width: 760px; }
#chat .user { background: #d9fdd3; border-color: #d9fdd3; }
#chat .bot { background: #ffffff; border-color: #ffffff; }
#chat .user *, #chat .bot * { color: #111b21; }
#chat .bot a { color: #027eb5; text-decoration: underline; }

#bar { flex: 0 0 auto; padding: 10px 16px 4px; gap: 10px; background: #f0f2f5;
  align-items: center; }
#bar textarea, #bar input { background: #ffffff; color: #111b21; border-radius: 8px; }
#send { background: #00a884; border: none; color: #ffffff; }
#notice { flex: 0 0 auto; padding: 0 16px 8px; background: #f0f2f5; }
#notice * { font-size: 12px; color: #667781; }

#all-laws { flex: 0 0 auto; margin-top: auto; }
#all-laws, #all-laws div { padding: 0 !important; }
#all-laws a { display: block; padding: 12px; border: 1px solid #d1d7db; border-radius: 8px;
  text-align: center; text-decoration: none; }
#all-laws a:hover { background: #f5f6f6; }

/* The reader: a full law beside the chat. ON_LOAD below makes it. */
#reader { display: none; flex: 0 0 46%; min-width: 0; height: 100dvh; flex-direction: column;
  background: #ffffff; border-left: 1px solid #d1d7db; }
#app.reading #reader { display: flex; }
#reader nav { display: flex; gap: 8px; padding: 10px 12px; background: #f0f2f5; }
#reader nav a, #reader nav button { padding: 6px 12px; font-size: 14px; color: #111b21;
  background: #ffffff; border: 1px solid #d1d7db; border-radius: 8px; text-decoration: none;
  cursor: pointer; }
#reader nav button:last-child { margin-left: auto; }
#reader iframe { flex: 1 1 0; width: 100%; border: 0; }

/* The button that hides the sidebar. When hidden, a narrow strip stays for the button. */
#toggle-side { position: absolute; top: 14px; left: 292px; z-index: 10; width: 36px; height: 36px;
  min-width: 0 !important; padding: 0;  /* Gradio wants at least 160px */
  font-size: 18px; line-height: 1; color: #111b21; background: #ffffff; border: none;
  border-radius: 8px; cursor: pointer; }
#toggle-side:hover { background: #e9edef; }
#app.side-closed { padding-left: 52px; }
#app.side-closed #side { display: none; }
#app.side-closed #toggle-side { left: 8px; }

/* On a phone: the list on top, the chat below it. */
@media (max-width: 768px) {
  #app { flex-direction: column; }
  /* Two buttons next to each other, then the chats. Only the chats scroll. */
  #side { flex: 0 0 auto !important; width: 100%; height: auto; display: grid;
    grid-template-columns: 1fr 1fr; gap: 10px; overflow: visible; border-right: none;
    border-bottom: 1px solid #d1d7db; }
  #side > * { grid-column: 1 / -1; min-width: 0 !important; }
  #side > #new-chat { grid-column: 1; }
  #side > #all-laws { grid-column: 2; grid-row: 2; margin: 0; }
  #all-laws a { padding: 10px 4px; }
  #side > #chats { max-height: 16dvh; overflow-y: auto; }
  #main { width: 100%; height: auto; min-height: 0; }
  #toggle-side, #app.side-closed #toggle-side { top: 8px; left: auto; right: 12px; }
  #app.side-closed { padding: 52px 0 0; }
}
"""
# Runs in the browser when the page opens.
ON_LOAD = """() => {
  // Our colours are light, so we always use the light version of the page.
  document.body.classList.remove('dark');

  const app = document.getElementById('app');
  if (!app || document.getElementById('reader')) return;

  // The button that shows or hides the sidebar. The browser remembers the choice.
  const toggle = document.createElement('button');
  toggle.id = 'toggle-side';
  toggle.type = 'button';
  toggle.textContent = '☰';
  app.append(toggle);

  const setSide = (open) => {
    app.classList.toggle('side-closed', !open);
    toggle.title = open ? 'Hide sidebar' : 'Show sidebar';
    toggle.setAttribute('aria-label', toggle.title);
    toggle.setAttribute('aria-expanded', String(open));
  };
  let hiddenForReader = false;  // true = we hid it to make room for a law
  toggle.addEventListener('click', () => {
    const open = app.classList.contains('side-closed');
    hiddenForReader = false;
    setSide(open);
    try { localStorage.setItem('side', open ? 'open' : 'closed'); } catch {}
  });
  let saved = null;
  try { saved = localStorage.getItem('side'); } catch {}  // blocked in some private windows
  setSide(saved !== 'closed');

  // The reader panel: three controls and a frame that shows the law.
  const reader = document.createElement('aside');
  reader.id = 'reader';
  reader.setAttribute('aria-label', 'Full law');
  reader.innerHTML = '<nav><button type="button" data-do="list">All laws</button>' +
    '<a target="_blank" rel="noopener">Open in a new tab</a>' +
    '<button type="button" data-do="close">Close</button></nav>';
  app.append(reader);

  const isLaw = (url) => url.origin === location.origin && /^[/]laws([/]|$)/.test(url.pathname);

  const show = (address) => {
    const url = new URL(address, location.origin);
    if (!isLaw(url)) return;
    // A new frame every time: a PDF that is already open doesn't jump to another page.
    reader.querySelector('iframe')?.remove();
    const frame = document.createElement('iframe');
    frame.title = 'Full law';
    // For the PDF viewer: no thumbnails, and as wide as the panel, so the text is readable.
    const view = 'navpanes=0&view=FitH';
    frame.src = url.pathname.endsWith('.pdf')
      ? url.href + (url.hash ? '&' : '#') + view
      : url.href;
    reader.append(frame);
    reader.querySelector('a').href = url.href;
    app.classList.add('reading');
    if (innerWidth <= 1100 && !app.classList.contains('side-closed')) {
      hiddenForReader = true;
      setSide(false);
    }
  };

  const close = () => {
    app.classList.remove('reading');
    if (hiddenForReader) setSide(true);
    hiddenForReader = false;
    reader.querySelector('iframe')?.remove();
  };

  reader.addEventListener('click', (event) => {
    const action = event.target.dataset.do;
    if (action === 'list') show('/laws');
    if (action === 'close') close();
  });

  // A click on a link to a law opens the reader. On phones, or if the browser can't show
  // PDFs inside a page, the link opens a new tab as usual.
  document.addEventListener('click', (event) => {
    const link = event.target.closest('a[href]');
    if (!link || reader.contains(link) || event.metaKey || event.ctrlKey) return;
    if (innerWidth <= 768 || navigator.pdfViewerEnabled === false) return;
    if (!isLaw(new URL(link.href, location.href))) return;
    event.preventDefault();
    event.stopPropagation();
    show(link.href);
  }, true);

  // The list of laws runs inside the frame and tells us which law was clicked.
  addEventListener('message', (event) => {
    if (event.origin === location.origin && typeof event.data?.openLaw === 'string') {
      show(event.data.openLaw);
    }
  });
}"""

# analytics_enabled=False: Gradio should not send usage data anywhere.
with gr.Blocks(title="CiteWise", analytics_enabled=False, fill_width=True) as page:
    session = gr.State(Session)  # a function here = every visitor gets their own Session

    with gr.Row(elem_id="app"):
        with gr.Column(elem_id="side"):
            gr.Markdown(TITLE)
            new_chat_button = gr.Button("New chat", elem_id="new-chat")
            chat_list = gr.Radio(
                choices=[("New chat", 1)],
                value=1,
                show_label=False,
                container=False,
                elem_id="chats",
            )
            gr.HTML('<a href="/laws" target="_blank">Browse all laws</a>', elem_id="all-laws")
        with gr.Column(elem_id="main"):
            chat_view = gr.Chatbot(
                elem_id="chat",
                show_label=False,
                layout="bubble",
                buttons=[],
                feedback_options=None,
                placeholder="### Ask a question about EU banking law",
                examples=[{"text": example} for example in EXAMPLES],
            )
            with gr.Row(elem_id="bar"):
                message_box = gr.Textbox(
                    show_label=False,
                    container=False,
                    placeholder="Message (no private details)",
                    max_length=500,
                    scale=8,
                )
                send_button = gr.Button("Send", elem_id="send", scale=1, min_width=90)
            gr.Markdown(NOTICE, elem_id="notice")

    changes = [message_box, chat_view, chat_list]

    # Clicking Send and pressing Enter do the same thing.
    # "once" = ignore a second message while we are still answering the first.
    gr.on(
        [send_button.click, message_box.submit],
        send,
        inputs=[message_box, session],
        outputs=changes,
        trigger_mode="once",
        show_progress="hidden",
    )
    chat_view.example_select(
        send_example, inputs=session, outputs=changes, trigger_mode="once", show_progress="hidden"
    )
    new_chat_button.click(new_chat, inputs=session, outputs=changes, show_progress="hidden")
    # ".input" = only when the visitor clicks, not when our own code changes the list.
    chat_list.input(
        open_chat, inputs=[chat_list, session], outputs=changes, show_progress="hidden"
    )
