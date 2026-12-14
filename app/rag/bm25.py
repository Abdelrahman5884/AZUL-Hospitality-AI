import re

from rank_bm25 import BM25Okapi


class BM25Index:
    def __init__(self):
        self.documents: list[dict] = []
        self.bm25: BM25Okapi | None = None

    def build(self, documents: list[dict]) -> None:
        self.documents = list(documents)

        if not self.documents:
            self.bm25 = None
            return

        tokenized_documents = [
            self._tokenize(
                f'{doc.get("question", "")} '
                f'{doc.get("answer", "")}'
            )
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:

        if self.bm25 is None or not self.documents:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for index in ranked_indices[:top_k]:
            score = float(scores[index])

            if score <= 0:
                continue

            result = dict(self.documents[index])
            result["bm25_score"] = score

            results.append(result)

        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        text = text.lower()

        # Remove punctuation
        text = re.sub(
            r"[^\w\s\u0600-\u06ff]",
            " ",
            text,
        )

        # Normalize Arabic letters
        text = text.replace("أ", "ا")
        text = text.replace("إ", "ا")
        text = text.replace("آ", "ا")
        text = text.replace("ة", "ه")
        text = text.replace("ى", "ي")

        # Remove Arabic diacritics
        text = re.sub(
            r"[\u064B-\u065F\u0670]",
            "",
            text,
        )

        # Arabic → English semantic aliases
        aliases = {
            "تليفون": "phone telephone mobile contact",
            "التليفون": "phone telephone mobile contact",
            "هاتف": "phone telephone mobile contact",
            "الهاتف": "phone telephone mobile contact",
            "رقم": "number",
            "الرقم": "number",
            "ايميل": "email",
            "الإيميل": "email",
            "الايميل": "email",
            "بريد": "email",
            "البريد": "email",
            "عنوان": "address",
            "العنوان": "address",
            "موقع": "location address",
            "الموقع": "location address",
            "واي": "wifi",
            "واي فاي": "wifi",
            "وايفاي": "wifi",
            "باركينج": "parking",
            "ركنه": "parking",
            "فطار": "breakfast",
            "افطار": "breakfast",
            "الفطار": "breakfast",
            "دخول": "check in",
            "الخروج": "check out",
            "خروج": "check out",
            "3andoko": "عندكم لديكم",
            "3andkom": "عندكم لديكم",
            "3andco": "عندكم لديكم",
            "3andko": "عندكم لديكم",

            "3ayz": "عايز اريد",
            "3ayza": "عايزه اريد",
            "3ayzin": "عايزين نريد",
            "3ayzen": "عايزين نريد",

            "7aga": "حاجه شيء",
            "7agat": "حاجات اشياء",

            "5edma": "خدمه",
            "5edmat": "خدمات",

            "8orfa": "غرفه",
            "8oraf": "غرف",

            "2ana": "انا",
            "2eh": "ايه ماذا",
            "2ay": "اي",

            "el": "ال",
            "al": "ال",

            "fe": "في",
            "fi": "في",
            "feh": "فيه يوجد",
            "fih": "فيه يوجد",

            "msh": "مش ليس",
            "mesh": "مش ليس",

            "mafeesh": "مفيش لا يوجد",
            "mafe4": "مفيش لا يوجد",

            "3ala": "علي",
            "3al": "علي",
            "3and": "عند",
            "3andy": "عندي",

            "kam": "كام كم",
            "emta": "امتي متي",
            "emty": "امتي متي",

            "fen": "فين اين",
            "fein": "فين اين",

            "leh": "ليه لماذا",
            "leeh": "ليه لماذا",

            "ezay": "ازاي كيف",
            "ezzay": "ازاي كيف",

            "eh": "ايه ماذا",
            "eih": "ايه ماذا",

            "da": "ده هذا",
            "de": "دي هذه",
            "di": "دي هذه",

            "delwa2ty": "دلوقتي حاليا",
            "dlwa2ty": "دلوقتي حاليا",

            "bokra": "بكره غدا",
            "embare7": "امبارح امس",

            # Franco hotel/contact terms
            "ra2m": "رقم",
            "raqam": "رقم",

            "phone": "phone تليفون هاتف رقم",
            "telephone": "telephone تليفون هاتف رقم",
            "tel": "تليفون هاتف",
            "mobile": "موبايل هاتف",

            "email": "email ايميل بريد",
            "mail": "email ايميل بريد",

            "wifi": "wifi واي فاي انترنت",
            "parking": "parking باركينج موقف ركنه",
            "breakfast": "breakfast فطار افطار",

            "checkin": "checkin دخول تسجيل الدخول",
            "checkout": "checkout خروج تسجيل الخروج",

            "room": "room غرفه",
            "rooms": "rooms غرف",

            "pool": "pool حمام سباحه",

            "restaurant": "restaurant مطعم",

            "booking": "booking حجز",
            "reservation": "reservation حجز",
        }

        words = text.split()

        expanded_words = []

        for word in words:
            expanded_words.append(word)

            alias = aliases.get(word)

            if alias:
                expanded_words.extend(alias.split())

        return expanded_words