# Custom instructions

In the desktop app, open **Settings → Custom instructions**. On the Ultron dashboard, open the **Settings** drawer and expand **Custom instructions**. Both editors use the same settings on the connected OpenUltron server.

1. Turn on **Use custom instructions**.
2. Enter any background you want the model to consider in **About you**. Put general response preferences in **Custom instructions**.
3. Choose which channels to personalize. A spoken request uses the voice settings. A typed request uses the text settings even when the dashboard reads the answer aloud.
4. Choose a language for each channel and add any specific formatting or explanation preferences. **Follow my question** keeps automatic language selection. Tanglish uses Latin letters for text and a mix of Tamil script and English for speech synthesis.
5. Select **Save changes**. The next request uses the saved version. A turn in progress keeps its previous settings.

Switching personalization off retains the saved values. To remove the saved text, clear the fields and save. If another window saved first, copy any edits you need before reloading the newer version.

## Privacy and actions

Settings start empty and disabled. The server stores them as plain UTF-8 JSON in its configuration directory, normally `~/.openjarvis/custom_instructions.json`. Keep passwords and keys out of these fields. An enabled channel sends the relevant settings to the model answering that request. Use local-only mode to keep model processing on the PC. When owner lock is active, only an authorized owner window can read or edit settings or use them in an answer.

Personalization applies to conversational model replies and new Gmail draft bodies. For example, set a preference such as “Start email bodies with Hello team and use a short closing.” The request channel selects the preferences. The editor leaves the recipient and subject unchanged. Review the full preview before confirming. Cancel to discard the draft. Changing settings does not edit an existing pending draft.

The tool planner never receives the settings. A separate model call without tools edits the reply or email body. This can take extra time. If editing fails or changes source references, the original is used. Drafts from the offline fallback and bodies containing detected secrets skip editing. Direct commands, fixed messages, Pilot actions and confirmation prompts keep their existing behavior.

## Verification

The feature branch runs the Python reply, agent, voice and routing tests on Windows and Linux. The frontend job runs component tests and the production build, then opens both editors in Chrome against a temporary FastAPI test instance. The tests use synthetic inputs and mocked providers. They do not access a real inbox, send mail or need microphone access.
