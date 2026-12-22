import functools
import json
import re
import time
import uuid
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
import anyio
from langchain_core.callbacks import UsageMetadataCallbackHandler
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from .data_model import (
    ChangeDeliveryAddressSlots,
    ChatBotState,
    PromoCodeErrorSlots,
    TaskStatus,
    TrackDeliveryDelaySlots,
)
from .llm import LlmDeadline, create_llm, get_llm_settings, log_token_usage
from .relational_database import RelationalDatabase

UPDATE_STATE_PROMPT_FILE_NAME = "./resources/dst_ecommerce_support_chatbot_prompt.txt"


@functools.lru_cache(maxsize=1)
def get_base_llm():
    # Created once per process and shared by all requests, from the LLM_* settings
    return create_llm(get_llm_settings())


def warm_up_llm():
    """Sends the system prompt to the model once, so it is loaded and has the prompt cached before the first turn."""
    settings = get_llm_settings()
    get_base_llm()
    # Same settings as the turns, so Ollama keeps the model loaded as it is, but with a one token reply
    llm = create_llm(settings, max_output_tokens=1)
    started = time.monotonic()
    llm.invoke([SystemMessage(content=read_prompt(UPDATE_STATE_PROMPT_FILE_NAME)), HumanMessage(content="Hi")])
    print("LLM warmed up in %.1fs" % (time.monotonic() - started))


@functools.lru_cache(maxsize=None)
def read_prompt(file_name):
    # Prompts are read from disk once per process. Restart the server to pick up an edited prompt.
    with open(file_name, "r") as prompt_file:
        return prompt_file.read()


# Real order ids are ORD- followed by exactly 7 digits
ORDER_ID_PATTERN = re.compile(r"ORD-\d{7}", re.IGNORECASE)
# Anything the customer may have meant as an order id: "ORD-" or "ORD" and a digit, up to the end of the word.
# "ORD-0000123313424124" or "ORD-12a" are attempts at an order id, while "order" is not.
ORDER_ID_LIKE_PATTERN = re.compile(r"\bORD(?:-[A-Z0-9-]*|\d[A-Z0-9-]*)", re.IGNORECASE)
# The flows that need an order id, which reply to a mistyped one by saying it is invalid
ORDER_ID_INTENTS = ("TRACK_DELIVERY_DELAY", "CHANGE_DELIVERY_ADDRESS", "CASHBACK_NOT_RECEIVED")
SUPPORTED_INTENTS = ("TRACK_DELIVERY_DELAY", "CHANGE_DELIVERY_ADDRESS", "PROMO_CODE_ERRORS", "CASHBACK_NOT_RECEIVED")
FINISHED_STATUSES = (TaskStatus.COMPLETED, TaskStatus.FAILED)
# The intents whose status is set by the code rather than the LLM, with the state field holding their slots
CORRECTED_INTENTS = {
    "TRACK_DELIVERY_DELAY": "track_delivery_delay",
    "CHANGE_DELIVERY_ADDRESS": "change_delivery_address",
    "CASHBACK_NOT_RECEIVED": "cashback_not_received",
    "PROMO_CODE_ERRORS": "promo_code_errors",
}
# Part of each flow's question for its order id, to tell whether a flow already asked for one
ORDER_ID_QUESTIONS = {
    "TRACK_DELIVERY_DELAY": "share the order id for the delivery you're asking about",
    "CASHBACK_NOT_RECEIVED": "share the order id for which you haven't received the cashback",
    "CHANGE_DELIVERY_ADDRESS": "Could you please share order id",
}
# Said before a flow the customer left unfinished picks up again, e.g. after "before that, update my address"
RESUME_MESSAGES = {
    "PROMO_CODE_ERRORS": "Now, let's look at your promo code issue.",
    "CASHBACK_NOT_RECEIVED": "Now, let's look at your missing cashback.",
    "CHANGE_DELIVERY_ADDRESS": "Now, let's look at your address change.",
    "TRACK_DELIVERY_DELAY": "Now, let's look at your delivery delay.",
}
# Words that show a message is about a flow. The LLM can only move a conversation to a flow the message mentions.
# Listed in priority order for messages that mention several flows, with address changes first as in the prompt.
INTENT_KEYWORDS = {
    "CHANGE_DELIVERY_ADDRESS": re.compile(r"\baddress\b|\bdeliver\b.*\bto\b|\bship\b.*\bto\b", re.IGNORECASE),
    "CASHBACK_NOT_RECEIVED": re.compile(r"\bcash[\s-]?back\b|\bmoney back\b|\bwallet\b", re.IGNORECASE),
    "PROMO_CODE_ERRORS": re.compile(r"\b(?:promo|promotional|coupon|voucher|discount|code)\b", re.IGNORECASE),
    # Phrases rather than the bare word "late", so that an address like "5 Late Road" doesn't count
    "TRACK_DELIVERY_DELAY": re.compile(
        r"\b(?:delay|delays|delayed|(?:is|running|so|very|too|delivered|arriving) late|arrive|arrives|arrived|arriving|"
        r"where is|where's|track|tracking|taking so long|shown up|show up|not delivered|been delivered|eta)\b",
        re.IGNORECASE),
}


# Closing words. A message made up only of these phrases ("Ok, thanks", "Got it, bye") gets a polite reply instead
# of a repeat of the last flow's result. Longer phrases come first so that "thank you" wins over "thank".
THANKS_PHRASES = (
    "thank you so much", "thank you very much", "thanks so much", "thanks very much", "thanks a lot", "thanks a ton",
    "many thanks", "much appreciated", "appreciate it", "thank you", "thank u", "thanks", "thank", "thanx", "thx",
    "tysm", "ty", "cheers",
)
# Words that can only mean the customer is leaving. They end the chat even while a flow waits for details.
GOODBYE_PHRASES = (
    "have a nice day", "have a good day", "have a great day", "goodbye", "good bye", "bye bye", "see you",
    "take care", "bye",
)
# Words that usually mean the customer is done, but could also answer a flow's question, e.g. "No" to "share the
# order id". They end the chat only when no flow is waiting for details.
FAREWELL_PHRASES = (
    "that's all", "that is all", "that's it", "nothing else", "no thanks", "no thank you", "i'm good", "im good",
    "all good", "nope", "no",
)
ACKNOWLEDGEMENT_PHRASES = (
    "sounds good", "got it", "all right", "alright", "okay", "okk", "ok", "k", "sure", "great", "cool", "fine",
    "noted", "perfect", "nice", "awesome", "understood", "that helps", "that's helpful", "good", "will do",
)
# Words that can go with the phrases above without changing what the message means
CLOSING_FILLER_WORDS = (
    "for the help", "for your help", "for helping", "for the info", "for the information", "for checking",
    "for that", "again", "so much", "very much", "a lot", "really", "then", "and", "oh", "hmm", "mate", "sir",
    "madam",
)


def _phrase_pattern(phrases):
    return "|".join(re.escape(phrase) for phrase in sorted(phrases, key=len, reverse=True))


CLOSING_MESSAGE_PATTERN = re.compile(
    r"(?:(?:%s)\b\s*)+" % _phrase_pattern(
        THANKS_PHRASES + GOODBYE_PHRASES + FAREWELL_PHRASES + ACKNOWLEDGEMENT_PHRASES + CLOSING_FILLER_WORDS))
THANKS_PATTERN = re.compile(r"\b(?:%s)\b" % _phrase_pattern(THANKS_PHRASES))
GOODBYE_PATTERN = re.compile(r"(?<![\w'])(?:%s)(?![\w'])" % _phrase_pattern(GOODBYE_PHRASES))
FAREWELL_PATTERN = re.compile(r"(?<![\w'])(?:%s)(?![\w'])" % _phrase_pattern(FAREWELL_PHRASES))

ANYTHING_ELSE_QUESTION = "Is there anything else I can help you with ?"
THANKS_REPLY = "You're welcome! " + ANYTHING_ELSE_QUESTION
FAREWELL_REPLY = "Thank you for contacting us. Have a great day!"


def _normalize_closing_text(text):
    text = (text or "").lower().replace("’", "'")
    # Drops punctuation and emoji, keeping the apostrophes in "that's" and "i'm"
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", text)).strip()


def closing_message_kind(text):
    """Returns "goodbye", "farewell", "thanks" or "acknowledgement" for a message made up only of closing words,
    else None."""
    normalized = _normalize_closing_text(text)
    if not normalized or not CLOSING_MESSAGE_PATTERN.fullmatch(normalized):
        return None
    if GOODBYE_PATTERN.search(normalized):
        return "goodbye"
    if FAREWELL_PATTERN.search(normalized):
        return "farewell"
    if THANKS_PATTERN.search(normalized):
        return "thanks"
    return "acknowledgement"


# Complaints such as "That's too late" or "This is ridiculous". They get an apology rather than a repeat of the result.
FRUSTRATION_PATTERN = re.compile(
    r"\b(?:(?:too|so|very|way too|really) (?:late|long|slow)|taking (?:so|too|very) long|takes (?:so|too) long|"
    r"un-?acceptable|not acceptable|ridiculous|frustrat\w*|annoy\w*|disappoint\w*|terrible|horrible|awful|"
    r"pathetic|worst|useless|hopeless|not happy|unhappy|upset|angry|furious|fed up|sick of|tired of|"
    r"still waiting|still not|still hasn't|still haven't|poor service|bad service|no use|joke|nonsense|wtf)\b",
    re.IGNORECASE)
SORRY_PREFIX = "I'm really sorry for the inconvenience, and I understand how frustrating this is."


def is_frustrated(text):
    return FRUSTRATION_PATTERN.search((text or "").replace("\u2019", "'")) is not None


def find_mentioned_intents(text):
    mentioned = [intent for intent, pattern in INTENT_KEYWORDS.items() if pattern.search(text or "")]
    # "Where is my cashback?" is about the cashback, not a late delivery. Address changes can be asked alongside a delay.
    if "TRACK_DELIVERY_DELAY" in mentioned and ("CASHBACK_NOT_RECEIVED" in mentioned or "PROMO_CODE_ERRORS" in mentioned):
        mentioned.remove("TRACK_DELIVERY_DELAY")
    return mentioned


def _order_id_like_words(text):
    return [word.rstrip("-").upper() for word in ORDER_ID_LIKE_PATTERN.findall(text or "")]


def find_order_ids(text):
    # A whole word must be a valid id, so "ORD-12345678" or "ORD-1234567-8" doesn't count as "ORD-1234567"
    return [word for word in _order_id_like_words(text) if ORDER_ID_PATTERN.fullmatch(word)]


def find_invalid_order_ids(text):
    return [word for word in _order_id_like_words(text) if not ORDER_ID_PATTERN.fullmatch(word)]


def invalid_order_id_message(order_ids):
    return ("The order id %s you provided is invalid. A valid order id looks like ORD-1234567, with 7 digits after "
            "ORD-. Could you please check and share the correct order id ?" % ", ".join(order_ids))


def promo_code_in_text(promo_code, text):
    return bool(promo_code) and re.search(rf"(?<!\w){re.escape(promo_code)}(?!\w)", text or "", re.IGNORECASE) is not None


# A promo code the customer typed, found without the LLM: "the promo code is WINTER10", "code: winter10" or a bare
# "WINTER10". Codes have letters and digits, or are all capitals, so "the code is not working" gives nothing.
PROMO_CODE_AFTER_KEYWORD = re.compile(
    r"\b(?:promo(?:tional)?(?:\s+code)?|coupon(?:\s+code)?|voucher(?:\s+code)?|code)\s*(?:is|:|=|-|was)?\s*[\"'`]?"
    r"([A-Za-z0-9]{4,20})\b", re.IGNORECASE)
PROMO_CODE_BARE = re.compile(r"(?<![\w-])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{4,20}(?![\w-])")


def find_promo_code(text):
    text = text or ""
    for match in PROMO_CODE_AFTER_KEYWORD.finditer(text):
        word = match.group(1)
        if any(c.isdigit() for c in word) or (word.isalpha() and word.isupper()):
            return word.upper()
    match = PROMO_CODE_BARE.search(text)
    return match.group(0) if match else None


# Where a message gives an address: "address is X", "new address: X", "change it to X", "deliver ORD-1234567 to X"
ADDRESS_INTRO_PATTERNS = (
    re.compile(r"\baddress\s*(?:is|:|-|to|should be|will be|would be)\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:change|update|deliver|ship|send|move)\b.*?\bto\s+(.+)", re.IGNORECASE),
)
# What follows an address but isn't part of it: "X and the order id is ORD-1234567", "X for order ORD-1234567", "X please"
ADDRESS_TAIL_PATTERN = re.compile(
    r"(?:\s*[,.]?\s*(?:\b(?:and|for|of|with)\b\s+)?(?:\b(?:my|the|this)\b\s+)?\border(?:\s+id)?\b.*$)|"
    r"(?:\s*[,.]?\s*\b(?:please|thanks|thank you)\b.*$)", re.IGNORECASE)
# What can come before an address but isn't part of it: "Sorry, it is X", "Ok, the correct address is X"
ADDRESS_LEAD_PATTERN = re.compile(
    r"^(?:(?:sorry|ok|okay|oh|yes|actually|right|so|please|here(?:'s| is)?|it(?:'s| is)|that(?:'s| is)|"
    r"the (?:correct|right|new|full|complete) (?:one|address) is)\b[\s,.:;!-]*)+", re.IGNORECASE)
# Words that show some text is about a flow rather than being an address
NOT_ADDRESS_PATTERN = re.compile(r"\b(?:order|cash[\s-]?back|promo|code|coupon|wallet|delay|track)\b|\?", re.IGNORECASE)
# Words that show a whole message is a request rather than only an address
REQUEST_WORDS_PATTERN = re.compile(
    r"\b(?:could|can|would|will|please|change|update|want|need|help|before|after|address)\b", re.IGNORECASE)


def find_address(text, bare_allowed=False):
    """Returns the delivery address the customer typed in the message, or None.

    The LLM sometimes keeps an old address instead of the one in the message, so the code reads it too. Only text that
    looks like an address counts: it has a digit (house number or postal code) or a comma. With bare_allowed, as when
    the customer was just asked for an address, a message that is only an address counts too.
    """
    text = ORDER_ID_LIKE_PATTERN.sub(" ", text or "")
    candidates = [match.group(1) for pattern in ADDRESS_INTRO_PATTERNS for match in [pattern.search(text)] if match]
    if not candidates and bare_allowed and not NOT_ADDRESS_PATTERN.search(text) and \
            not REQUEST_WORDS_PATTERN.search(text):
        candidates = [text]
    for candidate in candidates:
        address = ADDRESS_LEAD_PATTERN.sub("", ADDRESS_TAIL_PATTERN.sub("", candidate).strip(" \t.,;:!-"))
        if len(address) >= 5 and re.search(r"[A-Za-z]", address) and re.search(r"\d|,", address) and \
                not NOT_ADDRESS_PATTERN.search(address):
            return address
    return None


# An Indian PIN code: 6 digits, not starting with 0, sometimes written as "360 003"
PIN_CODE_PATTERN = re.compile(r"(?<!\d)[1-9]\d{2} ?\d{3}(?!\d)")
INCOMPLETE_ADDRESS_MESSAGE = ("The address \"%s\" you provided doesn't look complete. Could you please share the full "
                              "delivery address, with the house number, street, city and PIN code ?")


def is_complete_address(address):
    """True for an address the delivery can be changed to: it has letters and a PIN code, and isn't about a flow."""
    return bool(address) and re.search(r"[A-Za-z]", address) is not None and \
        PIN_CODE_PATTERN.search(address) is not None and not NOT_ADDRESS_PATTERN.search(address)


def normalize_address(text):
    # Lets "12 MG Road, Pune" match "12 mg road pune" when checking what the customer typed
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


class ChatBotConversation:
    # Set when the LLM couldn't process the current message
    llm_failed = False
    # How the current message was handled: "answered" by the LLM, "keyword-fallback" when the LLM failed and the
    # message's keywords were used instead, "failed" when neither worked, or "not-needed" for a direct reply. Sent to
    # the client in the X-Chatbot-LLM header, since a keyword fallback otherwise looks like any other reply.
    llm_outcome = None
    # Set when the current message is answered without the LLM, e.g. "Ok, thanks" or "That's too late"
    direct_reply = None
    # Set when the customer sounds frustrated, so the flow's replies start with an apology
    frustrated = False
    # Mistyped order ids in the current message, when it has no valid one
    invalid_order_ids = ()
    # An address the customer gave that is too incomplete to change the delivery to, e.g. "my office"
    incomplete_address = None
    # Flows the customer asked for, earlier or in this message, so they may pick up again once the current one finishes
    resumable_intents = ()
    # False while resuming a flow that already asked for its order id, so it doesn't pick up one given for another flow
    use_shared_order_id = True
    # The conversation's turn lock while this message is processed, see lock_turn()
    turn_lock_token = None

    def __init__(self):
        self.relational_database = RelationalDatabase.get_instance()
        self.conversation_history = []
        self.current_chat_bot_state = ChatBotState()
        self.UPDATE_STATE_PROMPT_FILE_NAME = UPDATE_STATE_PROMPT_FILE_NAME

    # Set by tests to a fake model
    _base_llm = None

    @property
    def base_llm(self):
        # Only made when a message needs the LLM, since making it calls the LLM server to check the model. Creating,
        # closing and other requests then keep working while the LLM server is down.
        if self._base_llm is None:
            self._base_llm = get_base_llm()
        return self._base_llm

    @base_llm.setter
    def base_llm(self, llm):
        self._base_llm = llm

    def create(self, username):
        now = datetime.now()
        dt_formatted = now.strftime("%Y%m%d%H%M%S")
        # The random part keeps ids unique when a user starts two conversations in the same second, such as a retry
        # that reaches another server
        conversation_id = f"CONV#{dt_formatted}-{uuid.uuid4().hex[:12]}"
        created_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.relational_database.insert_conversation(username, conversation_id, created_at):
            return conversation_id
        else:
            return None

    def get_status(self, username, conversation_id):
        return self.relational_database.get_conversation_status(username, conversation_id)

    def update_chat_bot_state(self, username, conversation_id, user_message, message_id, sent_at):
        print("Current state:", self.current_chat_bot_state.model_dump_json(indent=2))
        print("Processing message:", user_message)

        system_prompt = read_prompt(self.UPDATE_STATE_PROMPT_FILE_NAME)
        conversation_history = " ".join(f"{x[0]}: {x[1]}" for x in self.conversation_history[-6:])
        state_json = self.current_chat_bot_state.model_dump_json(indent=2)

        # Build formatted text cleanly
        raw_message = (
            f"[PRIOR STATE]:\n{state_json}\n\n"
            f'Conversation History: "{conversation_history}"\n'
            f'User Turn: "{user_message}"'
        )

        updated_state = None
        try:
            # Convert raw newlines into standard escaped sequence or normalize
            human_message = raw_message.encode('utf-8').decode('unicode_escape')
            print("human_message:", human_message)

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message)
            ]
            # Inside the try, so an unreachable LLM server gets the same fallback as a failed call
            structured_llm = self.base_llm.with_structured_output(ChatBotState, method="json_mode")

            # 4. Invoke local model and return instantiated Pydantic object
            llm_settings = get_llm_settings()
            usage = UsageMetadataCallbackHandler()
            deadline = LlmDeadline(llm_settings.timeout_seconds)
            try:
                updated_state: ChatBotState = structured_llm.invoke(messages, config={"callbacks": [usage, deadline]})
            finally:
                log_token_usage(usage.usage_metadata, llm_settings)
        except Exception as e:
            # The model can abort or return invalid output. The customer's message is still recorded below.
            print("LLM failed to process the message:", e)
        print("Message is processed.")
        self._record_user_message(username, conversation_id, user_message, message_id, sent_at)
        if updated_state is not None:
            print("Updated state:", updated_state.model_dump_json(indent=2))
        return updated_state

    def _record_user_message(self, username, conversation_id, user_message, message_id, sent_at):
        self.conversation_history.append(("User", user_message))
        message_data = {
            "message_id": message_id,
            "sender": "User",
            "message": user_message,
            "sent_at": sent_at
        }
        self.relational_database.add_message(username, conversation_id, message_data)

    def _flow_awaiting_customer(self):
        # True while the current flow still needs something from the customer, e.g. an order id it asked for.
        # "Ok" then means "here it comes", so the flow should repeat its question rather than say goodbye.
        state = self.current_chat_bot_state
        slot_name = CORRECTED_INTENTS.get(state.primary_focus_intent)
        if slot_name is None:
            return False
        slots = type(getattr(ChatBotState(), slot_name)).model_validate(getattr(state, slot_name))
        return slots.status not in FINISHED_STATUSES and slots.status != TaskStatus.NOT_STARTED

    def _closing_reply(self, user_message):
        # Returns the reply to a closing message such as "Ok, thanks", or None if the message needs the usual handling
        kind = closing_message_kind(user_message)
        if kind == "goodbye":
            return FAREWELL_REPLY
        if kind is None or self._flow_awaiting_customer():
            return None
        last_system_message = next((message for sender, message in reversed(self.conversation_history)
                                    if sender == "System"), None)
        # Once "anything else?" has been asked, "no", "ok" or "thanks" all mean the customer is done
        if kind == "farewell" or (last_system_message or "").endswith(ANYTHING_ELSE_QUESTION):
            return FAREWELL_REPLY
        return THANKS_REPLY if kind == "thanks" else ANYTHING_ELSE_QUESTION

    def _apology_reply(self, user_message):
        # Returns an apology for a complaint about a finished flow, e.g. "That's too late" after a delay was reported.
        # Returns None if the message also asks for something, so the usual handling (with an apology) applies.
        state = self.current_chat_bot_state
        focus = state.primary_focus_intent
        if not is_frustrated(user_message) or _order_id_like_words(user_message) or self._flow_awaiting_customer():
            return None
        if any(intent != focus for intent in find_mentioned_intents(user_message)):
            return None
        if focus == "TRACK_DELIVERY_DELAY":
            delay = TrackDeliveryDelaySlots.model_validate(state.track_delivery_delay)
            if delay.status in FINISHED_STATUSES and delay.delivery_status == "DELAYED":
                # Only what the backend reported: the bot can't promise a faster delivery
                reason = "It has been held up because %s, and it" % delay.delay_reason if delay.delay_reason else "It"
                return ("I'm really sorry for the delay with order %s, and I understand how frustrating this is. "
                        "%s should now arrive by %s. %s" % (delay.order_id, reason, delay.revised_eta, ANYTHING_ELSE_QUESTION))
            if delay.status in FINISHED_STATUSES:
                return "%s %s %s" % (SORRY_PREFIX, self._delivery_delay_summary(delay), ANYTHING_ELSE_QUESTION)
        if focus is None:
            return None
        return "%s %s" % (SORRY_PREFIX, ANYTHING_ELSE_QUESTION)

    def _fallback_state(self, user_message):
        # Used when the LLM fails, e.g. with an invalid status value. Routing, order ids and statuses are worked out by
        # the code from the message anyway, so starting from the previous state still lets the customer switch flows
        # ("before that, update my address") or give an order id. Returns None when the message can't be placed.
        prior = self.current_chat_bot_state
        if not find_mentioned_intents(user_message) and prior.primary_focus_intent not in SUPPORTED_INTENTS:
            return None
        print("LLM failed, continuing from the previous state and the message's keywords")
        return ChatBotState.model_validate(prior.model_dump(warnings=False))

    def _customer_messages(self):
        return [message for sender, message in self.conversation_history if sender == "User"]

    def _resolve_order_id(self, updated_chat_bot_state, slot_order_id, prior_order_id, user_message):
        # An id in this message wins. An id from the LLM or an earlier turn only counts if the customer typed it.
        if self.invalid_order_ids:
            # The customer meant a new order but mistyped its id, so an earlier id must not be used in its place
            return None
        customer_order_ids = {order_id for message in self._customer_messages() for order_id in find_order_ids(message)}
        candidates = (slot_order_id, updated_chat_bot_state.global_order_id, prior_order_id,
                      self.current_chat_bot_state.global_order_id)
        if not self.use_shared_order_id:
            # Only the flow's own order id: the shared one may belong to a different request
            candidates = (slot_order_id, prior_order_id)
        return next(iter(find_order_ids(user_message)), None) or \
            next((candidate for candidate in candidates if candidate in customer_order_ids), None)

    def _finish_intent(self, slots, intent, status):
        state = self.current_chat_bot_state
        slots.status = status
        if intent in state.active_intents:
            state.active_intents.remove(intent)
        if status == TaskStatus.FAILED and intent not in state.blocked_intents:
            state.blocked_intents.append(intent)

    def _correct_promo_state(self, updated_chat_bot_state, user_message):
        # Status and promo code are not taken on trust from the LLM: a code only counts if the customer typed it
        intent = "PROMO_CODE_ERRORS"
        prior = PromoCodeErrorSlots.model_validate(self.current_chat_bot_state.promo_code_errors)
        # The LLM may miss a code, or be down, so a code in the message itself counts too
        llm_code = updated_chat_bot_state.promo_code_errors.promo_code
        typed_code = find_promo_code(user_message)

        if prior.status in FINISHED_STATUSES and prior.promo_code is not None:
            # A code typed in this message starts a new check, even the same one, as the cart may have changed
            promo_code = next((code for code in (llm_code, typed_code, prior.promo_code)
                                if promo_code_in_text(code, user_message)), None)
            if promo_code is None:
                updated_chat_bot_state.promo_code_errors = prior
                if intent in updated_chat_bot_state.active_intents:
                    updated_chat_bot_state.active_intents.remove(intent)
                return
            if intent not in updated_chat_bot_state.active_intents:
                updated_chat_bot_state.active_intents.append(intent)
            if intent in updated_chat_bot_state.blocked_intents:
                updated_chat_bot_state.blocked_intents.remove(intent)
        else:
            customer_messages = self._customer_messages()
            promo_code = next((code for code in (llm_code, typed_code, prior.promo_code)
                               if any(promo_code_in_text(code, message) for message in customer_messages)), None)

        updated_chat_bot_state.promo_code_errors = PromoCodeErrorSlots(
            status=TaskStatus.CHECKING_WITH_BACKEND if promo_code else TaskStatus.COLLECTING_SLOTS,
            promo_code=promo_code.upper() if promo_code else None)

    def _correct_address_state(self, updated_chat_bot_state, user_message):
        # This flow changes a real delivery, so its status, order id and address are not taken on trust from the LLM.
        intent = "CHANGE_DELIVERY_ADDRESS"
        prior = ChangeDeliveryAddressSlots.model_validate(self.current_chat_bot_state.change_delivery_address)
        llm_address = updated_chat_bot_state.change_delivery_address.new_address
        normalized_address = normalize_address(llm_address)

        def typed_in(messages):
            return bool(normalized_address) and any(normalized_address in normalize_address(message) for message in messages)

        def complete_or_none(address):
            # The delivery is only changed to a complete address, wherever it came from. Others are reported back.
            if address and not is_complete_address(address):
                self.incomplete_address = address
                return None
            return address

        if prior.status in FINISHED_STATUSES and prior.order_id is not None:
            # Only details typed in this message start a new request. Anything else must not change the address again.
            new_order_id = next((order_id for order_id in find_order_ids(user_message) if order_id != prior.order_id), None)
            new_address = complete_or_none(llm_address if typed_in([user_message]) else self._find_address(user_message))
            is_new_address = new_address is not None and normalize_address(new_address) != normalize_address(prior.new_address)
            # With a mistyped order id, the new address may be meant for another order, so nothing is changed
            if (new_order_id is None and not is_new_address) or self.invalid_order_ids:
                updated_chat_bot_state.change_delivery_address = prior
                updated_chat_bot_state.global_order_id = prior.order_id
                if intent in updated_chat_bot_state.active_intents:
                    updated_chat_bot_state.active_intents.remove(intent)
                return
            order_id = new_order_id or prior.order_id
            if intent not in updated_chat_bot_state.active_intents:
                updated_chat_bot_state.active_intents.append(intent)
            if intent in updated_chat_bot_state.blocked_intents:
                updated_chat_bot_state.blocked_intents.remove(intent)
        else:
            order_id = self._resolve_order_id(updated_chat_bot_state, updated_chat_bot_state.change_delivery_address.order_id,
                                              prior.order_id, user_message)
            customer_messages = self._customer_messages()
            # An address in this message wins over one given earlier
            message_address = llm_address if typed_in([user_message]) else self._find_address(user_message)
            if message_address:
                # A new address replaces an earlier one, even when it turns out to be incomplete
                new_address = complete_or_none(message_address)
            elif typed_in(customer_messages):
                new_address = complete_or_none(llm_address)
            else:
                normalized_prior = normalize_address(prior.new_address)
                new_address = complete_or_none(prior.new_address if normalized_prior and any(
                    normalized_prior in normalize_address(message) for message in customer_messages) else None)

        updated_chat_bot_state.change_delivery_address = ChangeDeliveryAddressSlots(
            status=TaskStatus.CHECKING_WITH_BACKEND if order_id and new_address else TaskStatus.COLLECTING_SLOTS,
            order_id=order_id, new_address=new_address)
        if order_id:
            updated_chat_bot_state.global_order_id = order_id

    def _find_address(self, user_message):
        # A message that is only an address counts when the bot's last message asked for one
        last_system_message = next((message for sender, message in reversed(self.conversation_history)
                                    if sender == "System"), "")
        return find_address(user_message, bare_allowed="address" in last_system_message.lower())

    def _correct_order_lookup_state(self, updated_chat_bot_state, intent, user_message):
        # For intents that only need an order id. Order ids and status are not taken on trust from the LLM: they come
        # from what the customer typed and from the previous turn's state.
        slot_name = CORRECTED_INTENTS[intent]
        slots_class = type(getattr(updated_chat_bot_state, slot_name))
        # State loaded from the database holds its task slots as plain dicts
        prior = slots_class.model_validate(getattr(self.current_chat_bot_state, slot_name))

        if prior.status in FINISHED_STATUSES and prior.order_id is not None:
            new_order_id = next((order_id for order_id in find_order_ids(user_message) if order_id != prior.order_id), None)
            if new_order_id is None:
                # Same order: keep the result, so a follow-up can't repeat the lookup or raise a second ticket
                setattr(updated_chat_bot_state, slot_name, prior)
                updated_chat_bot_state.global_order_id = prior.order_id
                if intent in updated_chat_bot_state.active_intents:
                    updated_chat_bot_state.active_intents.remove(intent)
                return
            setattr(updated_chat_bot_state, slot_name,
                    slots_class(status=TaskStatus.CHECKING_WITH_BACKEND, order_id=new_order_id))
            updated_chat_bot_state.global_order_id = new_order_id
            if intent not in updated_chat_bot_state.active_intents:
                updated_chat_bot_state.active_intents.append(intent)
            if intent in updated_chat_bot_state.blocked_intents:
                updated_chat_bot_state.blocked_intents.remove(intent)
            return

        order_id = self._resolve_order_id(updated_chat_bot_state, getattr(updated_chat_bot_state, slot_name).order_id,
                                          prior.order_id, user_message)
        setattr(updated_chat_bot_state, slot_name, slots_class(
            status=TaskStatus.CHECKING_WITH_BACKEND if order_id else TaskStatus.COLLECTING_SLOTS, order_id=order_id))
        if order_id:
            updated_chat_bot_state.global_order_id = order_id

    def _correct_focus_intent(self, updated_chat_bot_state):
        focus = updated_chat_bot_state.primary_focus_intent
        prior_focus = self.current_chat_bot_state.primary_focus_intent
        updated_chat_bot_state.active_intents = [intent for intent in updated_chat_bot_state.active_intents
                                                 if intent in SUPPORTED_INTENTS]
        if focus is None:
            # A message that names no intent (e.g. "thanks") must still get a reply from these flows
            if prior_focus in CORRECTED_INTENTS:
                updated_chat_bot_state.primary_focus_intent = prior_focus
        elif focus not in SUPPORTED_INTENTS:
            # The LLM sometimes puts other values here, such as an order id
            print("Ignoring unknown primary_focus_intent:", focus)
            candidates = updated_chat_bot_state.active_intents + [prior_focus]
            updated_chat_bot_state.primary_focus_intent = next((intent for intent in candidates
                                                                if intent in SUPPORTED_INTENTS), None)

    def _route_by_keywords(self, updated_chat_bot_state, user_message):
        llm_focus = updated_chat_bot_state.primary_focus_intent
        previous_state = self.current_chat_bot_state
        prior_focus = previous_state.primary_focus_intent
        mentioned = find_mentioned_intents(user_message)

        if len(mentioned) == 1:
            focus = mentioned[0]
        elif mentioned:
            focus = next((intent for intent in (llm_focus, prior_focus) if intent in mentioned), mentioned[0])
        elif llm_focus is not None and prior_focus in SUPPORTED_INTENTS:
            # e.g. "Thanks" or "It is ORD-1234567": nothing in the message asks to change flows
            focus = prior_focus
        else:
            focus = llm_focus
        if focus == llm_focus:
            return

        print("Routing to %s instead of the LLM's %s" % (focus, llm_focus))
        updated_chat_bot_state.primary_focus_intent = focus
        if llm_focus is not None:
            # The rejected flow wasn't asked for, so what the LLM changed in it this turn doesn't count
            slot_name = CORRECTED_INTENTS[llm_focus]
            slots_class = type(getattr(updated_chat_bot_state, slot_name))
            setattr(updated_chat_bot_state, slot_name, slots_class.model_validate(getattr(previous_state, slot_name)))
            if llm_focus in updated_chat_bot_state.active_intents and llm_focus not in previous_state.active_intents:
                updated_chat_bot_state.active_intents.remove(llm_focus)
        if focus not in updated_chat_bot_state.active_intents:
            updated_chat_bot_state.active_intents.append(focus)

    def _correct_intent_state(self, updated_chat_bot_state, intent, user_message):
        if intent == "PROMO_CODE_ERRORS":
            self._correct_promo_state(updated_chat_bot_state, user_message)
        elif intent == "CHANGE_DELIVERY_ADDRESS":
            self._correct_address_state(updated_chat_bot_state, user_message)
        elif intent in ("CASHBACK_NOT_RECEIVED", "TRACK_DELIVERY_DELAY"):
            self._correct_order_lookup_state(updated_chat_bot_state, intent, user_message)

    def _track_focus_intent(self, updated_chat_bot_state):
        # An unfinished flow must be in active_intents, or it is forgotten once the customer switches to another one.
        # The LLM sometimes sets primary_focus_intent without listing it there.
        focus = updated_chat_bot_state.primary_focus_intent
        slot_name = CORRECTED_INTENTS.get(focus)
        if slot_name is None or focus in updated_chat_bot_state.active_intents:
            return
        if getattr(updated_chat_bot_state, slot_name).status not in FINISHED_STATUSES:
            updated_chat_bot_state.active_intents.append(focus)

    def _keep_unfinished_intents(self, updated_chat_bot_state, user_message):
        # "But, before that, update my address" moves the focus, and the flow left unfinished must not be forgotten,
        # even if the LLM drops it from active_intents
        previous_state = self.current_chat_bot_state
        # Every keyword match counts here, including the delay one that routing drops next to cashback
        mentioned = tuple(intent for intent, pattern in INTENT_KEYWORDS.items() if pattern.search(user_message or ""))
        self.resumable_intents = tuple(previous_state.active_intents) + mentioned
        for intent in previous_state.active_intents:
            slot_name = CORRECTED_INTENTS.get(intent)
            if slot_name is None or intent in updated_chat_bot_state.active_intents or \
                    intent in updated_chat_bot_state.blocked_intents:
                continue
            prior = type(getattr(ChatBotState(), slot_name)).model_validate(getattr(previous_state, slot_name))
            if prior.status not in FINISHED_STATUSES:
                updated_chat_bot_state.active_intents.append(intent)

    def validate_and_correct(self, username, conversation_id, updated_chat_bot_state, user_message):
        # Only the code blocks a flow, when it fails. The LLM tends to mark a flow blocked when the customer puts it
        # aside ("before that, ..."), which would stop it from picking up again.
        updated_chat_bot_state.blocked_intents = list(self.current_chat_bot_state.blocked_intents)
        self.invalid_order_ids = () if find_order_ids(user_message) else tuple(find_invalid_order_ids(user_message))
        self.incomplete_address = None
        self._correct_focus_intent(updated_chat_bot_state)
        self._route_by_keywords(updated_chat_bot_state, user_message)

        self._keep_unfinished_intents(updated_chat_bot_state, user_message)

        # A finished task can't be reopened, or marked finished, by a turn about something else. A flow left waiting
        # keeps its details as they were too: the LLM tends to copy an order id given for another flow into it.
        waiting_intents = self.current_chat_bot_state.active_intents
        for intent, slot_name in CORRECTED_INTENTS.items():
            if updated_chat_bot_state.primary_focus_intent != intent:
                slots = getattr(updated_chat_bot_state, slot_name)
                prior = type(slots).model_validate(getattr(self.current_chat_bot_state, slot_name))
                if prior.status in FINISHED_STATUSES or slots.status in FINISHED_STATUSES or intent in waiting_intents:
                    setattr(updated_chat_bot_state, slot_name, prior)

        self._correct_intent_state(updated_chat_bot_state, updated_chat_bot_state.primary_focus_intent, user_message)
        self._track_focus_intent(updated_chat_bot_state)
        self.current_chat_bot_state = updated_chat_bot_state
        if not self.relational_database.update_chat_bot_state(username, conversation_id, self.current_chat_bot_state):
            print("Failed to update conversation state.")
        print("Post validation and correction")
        print("Current state:", self.current_chat_bot_state.model_dump_json(indent=2))
        return None

    def generate_message_update(self, username, conversation_id, message):
        time_epoch = int(time.time()*1000000)
        now = datetime.now()
        sent_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        message_data = {
            "message_id": f"sys-msg-{time_epoch}-0",
            "message": message,
            "sender": "System",
            "sent_at": sent_at
        }
        self.relational_database.add_message(username, conversation_id, message_data)
        message_update = {
            "event": "message-update",
            "data": {
                "username": username,
                "conversation_id": conversation_id,
                "message_id": f"sys-msg-{time_epoch}-0",
                "message": message,
                "sent_at": sent_at
            }
        }
        return json.dumps(message_update)

    def generate_message_complete(self, username, conversation_id):
        message_complete = {
            "event": "message-complete",
            "data": {
                "username": username,
                "conversation_id": conversation_id,
                "status": "done"
            }
        }
        return json.dumps(message_complete)

    def get_promo_code_policy(self, promo_code):
        # Mock backend lookup. Returns None for a code the backend doesn't know.
        minimum_cart_values = {"SUMMER20": 1000, "WINTER10": 1500}
        if promo_code not in minimum_cart_values:
            return None
        return {
            "promo_code": promo_code,
            "expiry_date": "2026-12-31",
            "minimum_cart_value": minimum_cart_values[promo_code],
        }

    def get_cart_value(self):
        return 1200

    def is_eligibile_for_address_change(self, order_id):
        return True, None

    def update_delivery_address(self, order_id, new_address):
        return True

    def get_cashback_details(self, order_id):
        # Mock backend lookup. cashback_status is one of NOT_ELIGIBLE, PENDING, CREDITED, OVERDUE.
        return {
            "order_id": order_id,
            "cashback_status": "PENDING",
            "cashback_amount": 150.0,
            "expected_credit_date": "2026-12-20",
            "credited_on": None,
            "credited_to": "wallet",
            "ineligibility_reason": None,
        }

    def raise_cashback_ticket(self, order_id):
        # Mock ticket creation for overdue cashback. Returns a ticket id, or None on failure.
        return f"TKT-CB-{order_id}"

    def get_delivery_delay_details(self, order_id):
        # Mock backend lookup. delivery_status is one of ON_TIME, DELAYED, DELIVERED, NOT_FOUND.
        return {
            "order_id": order_id,
            "delivery_status": "DELAYED",
            "delay_reason": "of bad weather on the delivery route",
            "revised_eta": "2026-12-20",
            "delivered_on": None,
        }

    def _send(self, username, conversation_id, message):
        self.conversation_history.append(("System", message))
        return self.generate_message_update(username=username, conversation_id=conversation_id, message=message)

    def _save_state(self, username, conversation_id):
        if not self.relational_database.update_chat_bot_state(username, conversation_id, self.current_chat_bot_state):
            print("Failed to update conversation state.")

    def _generate_promo_responses(self, username, conversation_id):
        promo = self.current_chat_bot_state.promo_code_errors

        if promo.status in FINISHED_STATUSES:
            result = promo.result_message or "I've already checked the code %s" % promo.promo_code
            yield self._send(username, conversation_id,
                             result.rstrip(".") + ". To check it again or try another code, please reply with the code.")
            return

        if promo.status != TaskStatus.CHECKING_WITH_BACKEND:
            yield self._send(username, conversation_id, "Could you please share the promo code ?")
            return

        yield self._send(username, conversation_id, "I'm checking with the backend ...")
        promo_code_policy = self.get_promo_code_policy(promo.promo_code)
        print("promo_code_policy:", promo_code_policy)
        if promo_code_policy is None:
            promo.result_message = "Your code %s is not a valid promo code. Please check the code and try again." % \
                promo.promo_code
            self._finish_intent(promo, "PROMO_CODE_ERRORS", TaskStatus.COMPLETED)
            self._save_state(username, conversation_id)
            yield self._send(username, conversation_id, promo.result_message)
            return
        cart_value = self.get_cart_value()
        print("cart_value:", cart_value)
        if promo_code_policy["expiry_date"] < datetime.now().date().isoformat():
            promo.result_message = "Your code %s expired on %s." % (promo.promo_code, promo_code_policy["expiry_date"])
        elif cart_value < promo_code_policy["minimum_cart_value"]:
            promo.result_message = ("Your cart value is lower than the promo code policy. Please add %d rupees worth of more items." %
                                    (promo_code_policy["minimum_cart_value"] - cart_value))
        else:
            promo.result_message = "Your code %s is valid and can be applied to your cart" % promo.promo_code
        self._finish_intent(promo, "PROMO_CODE_ERRORS", TaskStatus.COMPLETED)
        self._save_state(username, conversation_id)
        yield self._send(username, conversation_id, promo.result_message)

    def _delivery_delay_summary(self, delay):
        if delay.delivery_status == "DELIVERED":
            return "Our records show that order %s was delivered on %s." % (delay.order_id, delay.delivered_on)
        if delay.delivery_status == "ON_TIME":
            return "Your order %s is on time and should arrive by %s." % (delay.order_id, delay.revised_eta)
        if delay.delivery_status == "DELAYED":
            return "Your order %s is delayed because %s. It should now arrive by %s." % \
                (delay.order_id, delay.delay_reason, delay.revised_eta)
        return "I couldn't find delivery details for order %s. Please check the order id." % delay.order_id

    def _generate_delivery_delay_responses(self, username, conversation_id):
        delay = self.current_chat_bot_state.track_delivery_delay

        if delay.status in FINISHED_STATUSES:
            yield self._send(username, conversation_id, self._delivery_delay_summary(delay) +
                             " If your question is about a different order, please share its order id.")
            return

        if delay.status != TaskStatus.CHECKING_WITH_BACKEND:
            yield self._send(username, conversation_id,
                             "Could you please share the order id for the delivery you're asking about ? It looks like ORD-1234567.")
            return

        yield self._send(username, conversation_id, "I'm checking the delivery details for order %s ..." % delay.order_id)
        details = self.get_delivery_delay_details(delay.order_id)
        print("delivery_delay_details:", details)
        delay.delivery_status = details["delivery_status"]
        delay.delay_reason = details.get("delay_reason")
        delay.revised_eta = details.get("revised_eta")
        delay.delivered_on = details.get("delivered_on")
        final_status = TaskStatus.COMPLETED if delay.delivery_status in ("ON_TIME", "DELAYED", "DELIVERED") else TaskStatus.FAILED
        self._finish_intent(delay, "TRACK_DELIVERY_DELAY", final_status)
        self._save_state(username, conversation_id)
        yield self._send(username, conversation_id, self._delivery_delay_summary(delay))

    def _next_unfinished_intent(self):
        # A flow the customer asked for, earlier or alongside the current one, that hasn't finished yet. The LLM's
        # active_intents alone isn't enough, as it can list a flow nobody asked for.
        state = self.current_chat_bot_state
        for intent in state.active_intents:
            slot_name = CORRECTED_INTENTS.get(intent)
            if slot_name is None or intent == state.primary_focus_intent or intent in state.blocked_intents or \
                    intent not in self.resumable_intents:
                continue
            slots = type(getattr(ChatBotState(), slot_name)).model_validate(getattr(state, slot_name))
            if slots.status not in FINISHED_STATUSES:
                return intent
        return None

    def _generate_resumed_responses(self, username, conversation_id):
        # Once the current flow finishes, the next unfinished one picks up again: "Order X is late, change the address
        # to Y" gets the delay answered after the address change, and "before that, update my address" during a promo
        # code flow asks for the promo code again afterwards
        state = self.current_chat_bot_state
        resumed = set()
        while self._focus_slots().status in FINISHED_STATUSES:
            intent = self._next_unfinished_intent()
            if intent is None or intent in resumed:
                return
            resumed.add(intent)
            state.primary_focus_intent = intent
            # Details for this flow come from earlier messages, never from the message that finished the last one
            self.invalid_order_ids = ()
            self.incomplete_address = None
            # "Order X is late, change its address" is about one order, so the delay check reuses it. A flow that had
            # asked for its order id and was left waiting, e.g. a cashback question, may be about a different order
            # than the one just handled, so it asks again.
            self.use_shared_order_id = not self._asked_for_order_id(intent)
            try:
                self._correct_intent_state(state, intent, "")
            finally:
                self.use_shared_order_id = True
            self._save_state(username, conversation_id)
            yield self._send(username, conversation_id, RESUME_MESSAGES[intent])
            for event in self._generate_intent_responses(username, conversation_id, intent):
                yield event

    def _asked_for_order_id(self, intent):
        question = ORDER_ID_QUESTIONS.get(intent)
        return question is not None and any(sender == "System" and question in message
                                            for sender, message in self.conversation_history)

    def _focus_slots(self):
        state = self.current_chat_bot_state
        slot_name = CORRECTED_INTENTS[state.primary_focus_intent]
        return type(getattr(ChatBotState(), slot_name)).model_validate(getattr(state, slot_name))

    def _generate_address_responses(self, username, conversation_id):
        address = self.current_chat_bot_state.change_delivery_address
        intent = "CHANGE_DELIVERY_ADDRESS"

        if self.incomplete_address:
            message = INCOMPLETE_ADDRESS_MESSAGE % self.incomplete_address
            if address.status not in FINISHED_STATUSES and address.order_id is None:
                message += " Please also share the order id."
            yield self._send(username, conversation_id, message)
            return

        if address.status in FINISHED_STATUSES:
            if address.status == TaskStatus.COMPLETED:
                # The LLM can miss a second address, so this also has to work as the way to retry
                yield self._send(username, conversation_id,
                                 "The delivery address for order %s was already updated to %s. "
                                 "To change it again, please reply with just the new address." % (address.order_id, address.new_address))
                return
            if address.is_address_eligible_for_change is False:
                summary = "Order %s is not eligible for the address change." % address.order_id
            else:
                summary = "The address update for order %s encountered an error. Backend team is looking into it..." % address.order_id
            yield self._send(username, conversation_id,
                             summary + " If you need a different order or address, please share it.")
            return

        if address.status != TaskStatus.CHECKING_WITH_BACKEND:
            missing_fields = []
            if address.order_id is None:
                missing_fields.append("order id")
            if address.new_address is None:
                missing_fields.append("delivery address")
            yield self._send(username, conversation_id, "Could you please share %s ?" % " and ".join(missing_fields))
            return

        yield self._send(username, conversation_id, "I'm checking with the backend ...")
        time.sleep(1.0)
        (is_eligible, reason) = self.is_eligibile_for_address_change(address.order_id)
        address.is_address_eligible_for_change = is_eligible
        self._save_state(username, conversation_id)

        if not is_eligible:
            self._finish_intent(address, intent, TaskStatus.FAILED)
            self._save_state(username, conversation_id)
            yield self._send(username, conversation_id, "Your order is not eligible for the address change as %s." % reason)
            return

        yield self._send(username, conversation_id, "Your order is eligible for the address change.")
        address.status = TaskStatus.READY_FOR_EXECUTION
        yield self._send(username, conversation_id, "Updating the delivery address...")
        time.sleep(1.0)
        address_updated = self.update_delivery_address(order_id=address.order_id, new_address=address.new_address)
        # Saved before the reply goes out, so a dropped connection can't lead to the address being changed twice
        self._finish_intent(address, intent, TaskStatus.COMPLETED if address_updated else TaskStatus.FAILED)
        self._save_state(username, conversation_id)
        yield self._send(username, conversation_id, "Your address has been updated." if address_updated
                         else "Your address update encountered an error. Backend team is looking into it...")

    def _generate_cashback_responses(self, username, conversation_id):
        cashback = self.current_chat_bot_state.cashback_not_received
        intent = "CASHBACK_NOT_RECEIVED"

        if cashback.status in FINISHED_STATUSES:
            if cashback.ticket_id:
                summary = ("The cashback for order %s is delayed. Ticket %s is open and our team will credit it "
                           "within 3 business days of the ticket being raised." % (cashback.order_id, cashback.ticket_id))
            else:
                summary = "I've already checked the cashback for order %s (status: %s)." % (cashback.order_id, cashback.cashback_status)
            yield self._send(username, conversation_id,
                             summary + " If your question is about a different order, please share its order id.")
            return

        if cashback.status != TaskStatus.CHECKING_WITH_BACKEND:
            yield self._send(username, conversation_id, "Could you please share the order id for which you haven't received the cashback ? It looks like ORD-1234567.")
            return

        yield self._send(username, conversation_id, "I'm checking the cashback details for order %s ..." % cashback.order_id)
        details = self.get_cashback_details(cashback.order_id)
        print("cashback_details:", details)
        cashback.cashback_status = details["cashback_status"]
        cashback.cashback_amount = details["cashback_amount"]
        cashback.status = TaskStatus.READY_FOR_EXECUTION
        self._save_state(username, conversation_id)

        final_status = TaskStatus.COMPLETED
        amount = details["cashback_amount"] or 0
        if details["cashback_status"] == "NOT_ELIGIBLE":
            reason = details.get("ineligibility_reason") or "it does not meet the cashback offer terms"
            message = "Order %s is not eligible for cashback as %s." % (cashback.order_id, reason)
            final_status = TaskStatus.FAILED
        elif details["cashback_status"] == "CREDITED":
            credited_on = " on %s" % details["credited_on"] if details.get("credited_on") else ""
            message = ("Cashback of %.2f rupees for order %s was already credited to your %s%s. "
                       "Please check your %s transaction history." %
                       (amount, cashback.order_id, details["credited_to"], credited_on, details["credited_to"]))
        elif details["cashback_status"] == "PENDING":
            message = ("Cashback of %.2f rupees for order %s is being processed and will be credited to your %s by %s." %
                       (amount, cashback.order_id, details["credited_to"], details["expected_credit_date"]))
        else:  # OVERDUE or unknown status: escalate
            ticket_id = self.raise_cashback_ticket(cashback.order_id)
            if ticket_id:
                cashback.ticket_id = ticket_id
                message = ("Sorry, the cashback of %.2f rupees for order %s is delayed. I've raised ticket %s "
                           "and our team will credit it to your %s within 3 business days." %
                           (amount, cashback.order_id, ticket_id, details["credited_to"]))
            else:
                message = "Sorry, the cashback for order %s is delayed and I couldn't raise a ticket. Backend team is looking into it..." % cashback.order_id
                final_status = TaskStatus.FAILED
        yield self._send(username, conversation_id, message)

        self._finish_intent(cashback, intent, final_status)
        self._save_state(username, conversation_id)

    async def generate_responses(self, username, conversation_id):
        try:
            if self.llm_failed:
                yield self._send(username, conversation_id,
                                 "Sorry, I couldn't process that just now. Please try again.")
            elif self.direct_reply is not None:
                yield self._send(username, conversation_id, self.direct_reply)
            else:
                # The flows call the database, the mock backends and time.sleep, which would block the event loop and
                # every other request on this worker. Each step of the generator runs in the threadpool instead.
                async for event in iterate_in_threadpool(self._generate_flow_responses(username, conversation_id)):
                    yield event

            yield self.generate_message_complete(username=username,
                                                 conversation_id=conversation_id)
        finally:
            # The flows save the state as they reply, so the turn only ends here. Shielded, since a client that
            # disconnects cancels the stream and would otherwise cancel this too.
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self.unlock_turn, username, conversation_id)

    def _invalid_order_id_blocks_flow(self):
        # A mistyped order id gets "invalid" instead of a request for the order id or a repeat of an earlier result
        focus = self.current_chat_bot_state.primary_focus_intent
        if not self.invalid_order_ids or focus not in ORDER_ID_INTENTS:
            return False
        slots = getattr(self.current_chat_bot_state, CORRECTED_INTENTS[focus])
        return slots.status != TaskStatus.CHECKING_WITH_BACKEND

    def _generate_flow_responses(self, username, conversation_id):
        if self.frustrated:
            yield self._send(username, conversation_id, "I'm really sorry for the trouble.")
            if self.current_chat_bot_state.primary_focus_intent is None:
                yield self._send(username, conversation_id, "Could you please tell me more about the issue so I can help ?")
                return
        if self._invalid_order_id_blocks_flow():
            message = invalid_order_id_message(self.invalid_order_ids)
            address = self.current_chat_bot_state.change_delivery_address
            if self.current_chat_bot_state.primary_focus_intent == "CHANGE_DELIVERY_ADDRESS" and \
                    address.status not in FINISHED_STATUSES and address.new_address is None:
                message += " Please also share the new delivery address."
            yield self._send(username, conversation_id, message)
            return
        focus = self.current_chat_bot_state.primary_focus_intent
        if focus not in CORRECTED_INTENTS:
            return
        already_finished = self._focus_slots().status in FINISHED_STATUSES
        for event in self._generate_intent_responses(username, conversation_id, focus):
            yield event
        # Only when the flow finishes in this turn: a follow-up such as "Thanks" on a finished flow doesn't restart others
        if not already_finished:
            for event in self._generate_resumed_responses(username, conversation_id):
                yield event

    def _generate_intent_responses(self, username, conversation_id, intent):
        if intent == "PROMO_CODE_ERRORS":
            return self._generate_promo_responses(username, conversation_id)
        if intent == "CHANGE_DELIVERY_ADDRESS":
            return self._generate_address_responses(username, conversation_id)
        if intent == "TRACK_DELIVERY_DELAY":
            return self._generate_delivery_delay_responses(username, conversation_id)
        return self._generate_cashback_responses(username, conversation_id)

    def lock_turn(self, username, conversation_id):
        # Waits for a message still being processed in this conversation, so this one starts from the state it saves.
        # Returns False if it doesn't finish in time.
        self.turn_lock_token = self.relational_database.acquire_turn_lock(username, conversation_id)
        return self.turn_lock_token is not None

    def unlock_turn(self, username, conversation_id):
        # Safe to call more than once: only the first call releases the lock
        token, self.turn_lock_token = self.turn_lock_token, None
        if token is not None:
            try:
                self.relational_database.release_turn_lock(username, conversation_id, token)
            except Exception as e:
                # The lock expires on its own, so the conversation is only held up until then
                print("Failed to release the turn lock:", e)

    def update(self, username, conversation_id, message, message_id, sent_at):
        initial_data = self.relational_database.get_chat_bot_state(username=username,
                                                                       conversation_id=conversation_id)
        # Validating turns the saved flows' details back into their models. model_copy(update=...) left them as plain
        # dicts, which Pydantic warned about whenever the state was serialized.
        self.current_chat_bot_state = ChatBotState.model_validate(initial_data or {})
        self.conversation_history = self.relational_database.get_message_history(username=username,
                                                                                 conversation_id=conversation_id)
        self.frustrated = is_frustrated(message)
        self.direct_reply = self._closing_reply(message) or self._apology_reply(message)
        if self.direct_reply is not None:
            # Nothing for the LLM to do, and skipping it keeps the finished flows' state exactly as it was
            print("Replying without the LLM:", self.direct_reply)
            self.llm_outcome = "not-needed"
            self._record_user_message(username, conversation_id, message, message_id, sent_at)
            return
        updated_state = self.update_chat_bot_state(username, conversation_id, message, message_id, sent_at)
        self.llm_outcome = "answered"
        if updated_state is None:
            updated_state = self._fallback_state(message)
            self.llm_outcome = "keyword-fallback"
        if updated_state is None:
            # The saved state is left as it was, so the customer can simply try again
            self.llm_failed = True
            self.llm_outcome = "failed"
            return
        self.validate_and_correct(username, conversation_id, updated_state, message)

    def close(self, username, conversation_id, closed_by, close_reason):
        now = datetime.now()
        closed_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.relational_database.add_close_status(username, conversation_id, closed_by, close_reason, closed_at):
            return closed_at
        else:
            return None

    def is_closed(self, username, conversation_id):
        last_status = self.relational_database.get_last_status(username=username, conversation_id=conversation_id)
        if last_status is None or last_status["status"] == "closed":
            return True
        else:
            return False

if __name__ == "__main__":
    conversation = ChatBotConversation()
    username = "jerry.mouse"
    print(conversation.create(username))