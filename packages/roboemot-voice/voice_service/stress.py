"""Which word to stress. Language models mark words of praise, such as *fantastic*, whatever they are told, and that sounds acted.

So their mark only says which sentence deserves it. The stress goes to a word people lean on: "*so* good", "*never*", "*eight* minutes".
One list for all languages, because these words hardly clash."""

import re


def _words(text: str) -> set[str]:
    return set(text.split())


# These take the stress from the word right after them
DEGREE = _words("""so too really truly very absolutely totally completely incredibly così troppo davvero proprio veramente molto assolutamente
    tan muy demasiado realmente absolutamente totalmente si trop vraiment très tellement absolument totalement zu sehr wirklich total völlig
    tão muito demais так такой такая такое такие очень слишком правда совсем zo heel echt ontzettend helemaal tak bardzo zbyt naprawdę całkiem""")
# These take it from any word nearby in their sentence
NEARBY = 30  # characters
WHOLE = _words("""never always nothing nobody everything everyone mai sempre niente nulla nessuno nessuna tutto tutti tutta tutte
    nunca siempre nada nadie todo todos toda todas jamais toujours rien niemals immer nichts niemand alles ninguém tudo
    никогда всегда ничего никто всё все nooit altijd niets nigdy zawsze nic nikt wszystko wszyscy""")
# These keep it when the model chose them
KEEP = DEGREE | WHOLE | _words("""i you he she we they me him her us them my your his our their mine yours not no all only every both none
    now today tonight tomorrow yesterday here there again first last before after alone together enough already still one
    io tu lui lei noi voi loro te mio mia miei mie tuo tua tuoi tue suo sua suoi sue nostro nostra vostro vostra non solo soltanto ogni entrambi
    ora adesso subito oggi stasera domani ieri qui qua lì là ancora prima dopo insieme già abbastanza altrimenti uno una
    yo tú él ella nosotros mí ti mi tu su no sólo cada ahora hoy mañana ayer aquí allí juntos ya
    je toi moi lui elle nous vous mon ma ton ta son sa pas seul seulement chaque maintenant aujourd'hui demain hier ici là ensemble déjà
    ich du er sie wir ihr mir dir mich dich mein meine dein deine nicht kein keine nur jeder jede jetzt heute morgen gestern hier dort
    zusammen schon nie eu você ele ela nós meu minha seu sua não só cada agora hoje amanhã ontem aqui juntos já
    я ты он она мы вы мне тебе меня тебя мой моя твой твоя не нет только каждый сейчас сегодня завтра вчера здесь там вместе уже
    ik jij hij zij wij mij jou mijn jouw niet geen alleen elke nu vandaag morgen gisteren hier daar samen al
    ja ty on ona my wy mnie ciebie mój moja twój twoja nie tylko każdy teraz dziś dzisiaj jutro wczoraj tu tam razem już
    two three four five six seven eight nine ten eleven twelve twenty thirty hundred thousand
    due tre quattro cinque sei sette otto nove dieci undici dodici venti trenta cento mille
    dos tres cuatro cinco seis siete ocho nueve diez once doce veinte treinta cien mil
    deux trois quatre cinq six sept huit neuf dix onze douze vingt trente cent mille
    zwei drei vier fünf sechs sieben acht neun zehn elf zwölf zwanzig dreißig hundert tausend
    dois duas três quatro sete oito nove dez doze vinte trinta cem два две три четыре пять шесть семь восемь девять десять двадцать сто тысяча
    twee drie vijf zes zeven negen tien twaalf twintig honderd duizend dwa dwie trzy cztery pięć sześć siedem osiem dziewięć dziesięć sto tysiąc""")
# After one of these, the last word of a phrase is a thing: "in a *wig*", "the *secret*"
BEFORE_THINGS = _words("""a an the this that my your his her our their il lo la i gli le un uno una al allo alla ai agli alle del dello della dei
    dal dalla nel nella sul sulla el los las una unos unas les des du au aux ce cette der die das den dem des ein eine einen einem einer
    o os as um uma do da no na ao de het een""")
MARKED = re.compile(r"\*([^*]+)\*")
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
SENTENCE_EDGE = re.compile(r"[.!?\u2026:;]+")


def lean(text: str) -> str:
    """Move the stress to the word people would lean on, or leave it out."""
    if not (mark := MARKED.search(text)):
        return text
    plain = MARKED.sub(r"\1", text)
    start, end, word = mark.start(), mark.start() + len(mark[1]), mark[1].lower()
    if word in KEEP or word.isdigit():
        return text
    left = max((m.end() for m in SENTENCE_EDGE.finditer(plain, 0, start)), default=0)
    right = next((m.start() for m in SENTENCE_EDGE.finditer(plain, end)), len(plain))
    near = list(WORD.finditer(plain, left, right))
    earlier = [m for m in near if m.end() <= start]
    target = None
    if earlier and earlier[-1][0].lower() in DEGREE and not plain[:earlier[-1].start()].lower().endswith("vero e "):
        target = earlier[-1]
    elif found := [m for m in near if m[0].lower() in WHOLE and max(start - m.end(), m.start() - end) <= NEARBY]:
        target = min(found, key=lambda m: abs(m.start() - start))
    elif earlier and earlier[-1][0].lower() in BEFORE_THINGS and not re.match(r"\s*[^\W\d_]", plain[end:]):
        return text
    return f"{plain[:target.start()]}*{target[0]}*{plain[target.end():]}" if target else plain
