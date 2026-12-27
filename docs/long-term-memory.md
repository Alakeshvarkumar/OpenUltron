# Long-term memory in Ultron

Open **Settings → Long-term memory** in the Ultron dashboard, or **Settings → Ultron long-term memory** in the desktop settings screen. Turn on **Long-term voice and text memory** to start indexing new messages. It starts off. The general chat client's memory backend settings are separate.

## Try it

1. Type a detail such as “My Kestrel project uses teal labels.”
2. Start a fresh conversation or restart the app.
3. Ask by voice or text “What did I say about Kestrel?” or “Kestrel ஞாபகம் இருக்கா?” Ultron looks up matching notes on this PC. You can also ask “What did we discuss last month?”

Lookup uses SQLite full-text search and a shared set of saved facts. It matches words, including Tamil script, and returns up to three dated excerpts. Use a distinctive project name or phrase. Different spellings and translations may need a separate saved fact.

## What is stored

- The PC indexes your messages from ordinary voice and text conversations. It skips assistant output, camera turns, tool runs, pending approvals, detected secrets, and messages outside 6–2,000 characters. Detection is imperfect. Do not enter passwords or keys.
- **Import older chats** indexes eligible user messages from the latest 10,000 lines of shared dashboard history. This can include synced phone messages. The old desktop orb did not store its session history on disk.
- Up to 5,000 indexed messages are kept in the local SQLite database `ultron.db` under the Ultron configuration directory. The database is not encrypted by this feature. Protect the Windows account and backups.
- Explicit recall runs locally. For other questions, relevant notes can go to the configured answer model, including a cloud provider. Retrieved chat excerpts are excluded from tool planning, Gmail draft generation and action approval. Local-only turns are indexed separately from online recall. Older history imports lack the original mode and are eligible for online use.

## Manage memory

On the PC, **explicit saved facts** work even with automatic chat indexing off. Try these in the same conversation. You can switch between voice and typing.

| Goal | English | Tamil | Tanglish |
| --- | --- | --- | --- |
| Save a previous statement | Remember this | இதை மெமரில அப்டேட் பண்ணிக்கோ | Idha memory la update panniko |
| Set a fact | Remember my city is Chennai | என் நகரம் Chennai என்று நினைவில் வை | En city Chennai nu nyabagam vechuko |
| Change it | Update my city to Madurai | என் நகரம் Madurai என்று நினைவில் வை | En city Madurai nu nyabagam vechuko |
| Remove it | Forget my city | என் நகரம் மறந்துடு | En city marandhudu |
| Confirm | Confirm action | உறுதி செய் | Urudhi sei |
| Cancel | Cancel | வேண்டாம் | Venam |

Check the preview before confirming. A plain “yes” repeats it. A different request cancels the proposal. Approval expires after two minutes. Voice ID, if enabled, checks spoken approvals. The dashboard and spoken reply report successful changes and duplicates. To review the explicit facts in the current mode, ask “List my memories”.

“This” refers to the previous user statement supplied by the chat client. An immediate “forget that” or “update that to…” can also refer to a just-saved fact in the same conversation for up to five minutes. The parser recognizes specific patterns and common fields such as name, city, birthday and favorite color. It compares normalized spelling and field names, so translations and unrelated paraphrases can still require manual editing.

Local-only mode has a separate set of explicit facts. The manager labels them **Local-only saved fact**. Changes remove matching copies from the same mode’s search index. The original chat, other messages that mention the topic, and existing backups remain. Reimporting history can restore removed details.

Search, edit or delete an entry, or use **Add fact** to save a specific note. **Clear indexed chats** keeps saved facts and the original chat history. Importing again can restore previously removed messages. Turning the switch off pauses automatic indexing and lookup. Existing remember, recall and forget tools still operate on explicit facts under their own controls.

Memory management is available on the PC. If owner lock is enabled, use the authorized owner window. The new chat index is unavailable to remote phone requests.
