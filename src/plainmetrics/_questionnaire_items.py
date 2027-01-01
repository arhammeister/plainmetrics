"""Freshly written sample questionnaire items, in English and Bahasa Indonesia (added in 0.5.0).

Every item here was written for plainmetrics. None is copied from a published
scale. Each construct names the published source that defines it, so a
student can read the original scale, adapt the wording and cite it.

``{t}`` in an item is the thing the respondent rates (``"this company"``,
``"kedai kopi ini"``); ``{T}`` is the same with a capital first letter, for the
start of a sentence. Each construct has five positively worded items and one
reverse-worded item (agreeing with it means *less* of the construct).
"""

from __future__ import annotations

from dataclasses import dataclass

Pair = tuple[str, str]
"""Text as (English, Bahasa Indonesia)."""

#: What ``{t}`` means by default, by kind of construct.
TARGETS: dict[str, Pair] = {
    "offer": ("this company", "perusahaan ini"),
    "tech": ("this app", "aplikasi ini"),
    "org": ("my organization", "organisasi saya"),
    "behavior": ("using this product", "memakai produk ini"),
    "self": ("", ""),
}


@dataclass(frozen=True)
class Construct:
    """One construct with its fresh sample items and the source to cite."""

    key: str
    name: Pair
    code: str
    kind: str
    meaning: Pair
    source: str
    cite: str
    items: tuple[Pair, ...]
    reverse: Pair
    aliases: tuple[str, ...] = ()


def _c(
    key: str,
    name: Pair,
    code: str,
    kind: str,
    meaning: Pair,
    source: str,
    cite: str,
    items: list[Pair],
    reverse: Pair,
    aliases: tuple[str, ...] = (),
) -> Construct:
    assert len(items) == 5  # noqa: S101 - a fixed table, checked once at import
    return Construct(key, name, code, kind, meaning, source, cite, tuple(items), reverse, aliases)


CONSTRUCTS: tuple[Construct, ...] = (
    _c(
        "trust",
        ("Trust", "Kepercayaan"),
        "TRU",
        "offer",
        (
            "How much customers believe the business is honest and will look after them.",
            "Seberapa yakin pelanggan bahwa usaha ini jujur dan akan menjaga kepentingan mereka.",
        ),
        "Morgan, R. M., & Hunt, S. D. (1994). The commitment-trust theory of relationship marketing. "
        "Journal of Marketing, 58(3), 20-38.",
        "Morgan & Hunt, 1994",
        [
            (
                "{T} keeps the promises it makes to customers.",
                "{T} menepati janji yang dibuatnya kepada pelanggan.",
            ),
            ("I believe {t} is honest with me.", "Saya yakin {t} jujur kepada saya."),
            (
                "When I have a problem, {t} tries to treat me fairly.",
                "Saat saya punya masalah, {t} berusaha memperlakukan saya dengan adil.",
            ),
            (
                "{T} cares about my interests, not only about making money.",
                "{T} peduli pada kepentingan saya, bukan hanya mencari untung.",
            ),
            ("I feel safe when I deal with {t}.", "Saya merasa aman saat berurusan dengan {t}."),
        ],
        ("I often doubt what {t} tells me.", "Saya sering meragukan apa yang dikatakan {t}."),
        (
            "kepercayaan",
            "percaya",
            "trust in brand",
            "brand trust",
            "customer trust",
            "kepercayaan pelanggan",
        ),
    ),
    _c(
        "price_fairness",
        ("Price fairness", "Kewajaran harga"),
        "PRI",
        "offer",
        (
            "Whether customers feel the prices are reasonable for what they get.",
            "Apakah pelanggan merasa harganya masuk akal untuk yang mereka dapat.",
        ),
        "Xia, L., Monroe, K. B., & Cox, J. L. (2004). The price is unfair! A conceptual framework of price "
        "fairness perceptions. Journal of Marketing, 68(4), 1-15.",
        "Xia et al., 2004",
        [
            ("The prices at {t} are fair.", "Harga di {t} wajar."),
            (
                "What I pay at {t} matches what I get.",
                "Yang saya bayar di {t} sepadan dengan yang saya dapat.",
            ),
            (
                "{T} sets prices that are reasonable compared with similar places.",
                "{T} menetapkan harga yang masuk akal dibandingkan tempat sejenis.",
            ),
            (
                "{T} is open about its prices, with no hidden costs.",
                "{T} terbuka soal harga, tanpa biaya tersembunyi.",
            ),
            ("I can afford the prices at {t}.", "Harga di {t} terjangkau bagi saya."),
        ],
        ("The prices at {t} feel too high for me.", "Harga di {t} terasa terlalu mahal bagi saya."),
        (
            "price",
            "prices",
            "harga",
            "perceived price",
            "persepsi harga",
            "kewajaran harga",
            "price perception",
        ),
    ),
    _c(
        "service_quality",
        ("Service quality", "Kualitas layanan"),
        "SQ",
        "offer",
        (
            "How good the service feels: speed, friendliness, accuracy and a clean place.",
            "Seberapa baik layanan yang dirasakan: cepat, ramah, tepat dan tempat yang bersih.",
        ),
        "Parasuraman, A., Zeithaml, V. A., & Berry, L. L. (1988). SERVQUAL: A multiple-item scale for "
        "measuring consumer perceptions of service quality. Journal of Retailing, 64(1), 12-40.",
        "Parasuraman et al., 1988",
        [
            ("Staff at {t} serve me quickly.", "Karyawan {t} melayani saya dengan cepat."),
            ("Staff at {t} are friendly and polite.", "Karyawan {t} ramah dan sopan."),
            (
                "My orders at {t} come out the way I asked for them.",
                "Pesanan saya di {t} datang sesuai dengan yang saya minta.",
            ),
            (
                "The place and equipment at {t} look clean and well kept.",
                "Tempat dan peralatan di {t} terlihat bersih dan terawat.",
            ),
            (
                "When I need something, staff at {t} pay attention to me.",
                "Saat saya butuh sesuatu, karyawan {t} memperhatikan saya.",
            ),
        ],
        (
            "I often have to wait too long to be served at {t}.",
            "Saya sering harus menunggu terlalu lama untuk dilayani di {t}.",
        ),
        ("service", "kualitas layanan", "kualitas pelayanan", "pelayanan", "layanan", "servqual"),
    ),
    _c(
        "product_quality",
        ("Product quality", "Kualitas produk"),
        "PQ",
        "offer",
        (
            "How good the products are: well made, dependable and the same every time.",
            "Seberapa baik produknya: dibuat dengan baik, bisa diandalkan dan sama setiap kali.",
        ),
        "Garvin, D. A. (1987). Competing on the eight dimensions of quality. Harvard Business Review, "
        "65(6), 101-109.",
        "Garvin, 1987",
        [
            ("The products of {t} are made well.", "Produk {t} dibuat dengan baik."),
            ("The products of {t} do what they promise.", "Produk {t} sesuai dengan yang dijanjikan."),
            (
                "The quality of the products of {t} stays the same every time I buy.",
                "Kualitas produk {t} tetap sama setiap kali saya membeli.",
            ),
            (
                "The products of {t} are better than those of similar places.",
                "Produk {t} lebih baik daripada produk tempat sejenis.",
            ),
            (
                "I rarely find anything wrong with the products of {t}.",
                "Saya jarang menemukan kekurangan pada produk {t}.",
            ),
        ],
        ("The products of {t} often disappoint me.", "Produk {t} sering mengecewakan saya."),
        ("product", "quality", "kualitas produk", "kualitas", "mutu produk"),
    ),
    _c(
        "perceived_value",
        ("Perceived value", "Nilai yang dirasakan"),
        "PV",
        "offer",
        (
            "Whether what customers get is worth what they give (money, time and effort).",
            "Apakah yang didapat pelanggan sepadan dengan yang mereka berikan (uang, waktu dan tenaga).",
        ),
        "Sweeney, J. C., & Soutar, G. N. (2001). Consumer perceived value: The development of a multiple "
        "item scale. Journal of Retailing, 77(2), 203-220.",
        "Sweeney & Soutar, 2001",
        [
            ("Buying from {t} is worth my money.", "Membeli di {t} sepadan dengan uang saya."),
            (
                "{T} gives me more benefits than it costs me.",
                "{T} memberi saya manfaat lebih besar daripada biayanya.",
            ),
            (
                "Choosing {t} is a smart use of my time and money.",
                "Memilih {t} adalah cara cerdas memakai waktu dan uang saya.",
            ),
            (
                "Compared with other options, {t} gives good value.",
                "Dibandingkan pilihan lain, {t} memberi nilai yang baik.",
            ),
            (
                "I feel good about what I get from {t}.",
                "Saya merasa senang dengan apa yang saya dapat dari {t}.",
            ),
        ],
        ("I feel I lose out when I buy from {t}.", "Saya merasa rugi saat membeli di {t}."),
        ("value", "customer value", "nilai", "nilai pelanggan", "nilai yang dirasakan", "persepsi nilai"),
    ),
    _c(
        "satisfaction",
        ("Satisfaction", "Kepuasan"),
        "SAT",
        "offer",
        (
            "How happy customers are with what they got, compared with what they expected.",
            "Seberapa senang pelanggan dengan yang mereka dapat, dibandingkan dengan harapan mereka.",
        ),
        "Oliver, R. L. (1980). A cognitive model of the antecedents and consequences of satisfaction "
        "decisions. Journal of Marketing Research, 17(4), 460-469.",
        "Oliver, 1980",
        [
            ("Overall, I am happy with {t}.", "Secara keseluruhan, saya senang dengan {t}."),
            ("{T} meets what I expected.", "{T} memenuhi harapan saya."),
            (
                "My recent experiences with {t} have been good.",
                "Pengalaman saya akhir-akhir ini dengan {t} menyenangkan.",
            ),
            (
                "Dealing with {t} puts me in a good mood.",
                "Berurusan dengan {t} membuat suasana hati saya baik.",
            ),
            ("{T} does better than I thought it would.", "{T} lebih baik dari yang saya kira."),
        ],
        ("I am often unhappy after dealing with {t}.", "Saya sering kecewa setelah berurusan dengan {t}."),
        ("customer satisfaction", "kepuasan", "kepuasan pelanggan", "kepuasan konsumen", "puas"),
    ),
    _c(
        "loyalty",
        ("Loyalty", "Loyalitas"),
        "LOY",
        "offer",
        (
            "Whether customers come back, choose this business first and speak well of it.",
            "Apakah pelanggan kembali, memilih usaha ini lebih dulu dan membicarakannya dengan baik.",
        ),
        "Zeithaml, V. A., Berry, L. L., & Parasuraman, A. (1996). The behavioral consequences of service "
        "quality. Journal of Marketing, 60(2), 31-46.",
        "Zeithaml et al., 1996",
        [
            ("I will keep buying from {t}.", "Saya akan terus membeli di {t}."),
            (
                "{T} is my first choice when I need this kind of product.",
                "{T} adalah pilihan pertama saya saat butuh produk seperti ini.",
            ),
            (
                "I tell friends and family good things about {t}.",
                "Saya menceritakan hal-hal baik tentang {t} kepada teman dan keluarga.",
            ),
            (
                "I would stay with {t} even if a rival offered a small discount.",
                "Saya akan tetap memilih {t} walaupun pesaing menawarkan sedikit diskon.",
            ),
            (
                "I plan to use {t} more often in the coming months.",
                "Saya berencana lebih sering menggunakan {t} dalam beberapa bulan ke depan.",
            ),
        ],
        (
            "I would switch to another place without a second thought.",
            "Saya akan pindah ke tempat lain tanpa berpikir dua kali.",
        ),
        (
            "customer loyalty",
            "loyalitas",
            "loyalitas pelanggan",
            "loyalitas konsumen",
            "brand loyalty",
            "loyal",
        ),
    ),
    _c(
        "word_of_mouth",
        ("Word of mouth", "Getok tular (word of mouth)"),
        "WOM",
        "offer",
        (
            "How much customers talk about the business and recommend it to others.",
            "Seberapa sering pelanggan membicarakan usaha ini dan merekomendasikannya kepada orang lain.",
        ),
        "Harrison-Walker, L. J. (2001). The measurement of word-of-mouth communication and an investigation "
        "of service quality and customer commitment as potential antecedents. Journal of Service Research, "
        "4(1), 60-75.",
        "Harrison-Walker, 2001",
        [
            (
                "I recommend {t} to people who ask me for advice.",
                "Saya merekomendasikan {t} kepada orang yang meminta saran saya.",
            ),
            (
                "I talk about {t} with people I know.",
                "Saya membicarakan {t} dengan orang-orang yang saya kenal.",
            ),
            (
                "When I talk about {t}, I say positive things.",
                "Saat membicarakan {t}, saya menyampaikan hal-hal positif.",
            ),
            ("I have encouraged others to try {t}.", "Saya pernah mengajak orang lain mencoba {t}."),
            (
                "I share my good experiences with {t} on social media.",
                "Saya membagikan pengalaman baik saya dengan {t} di media sosial.",
            ),
        ],
        ("I would advise people to avoid {t}.", "Saya akan menyarankan orang lain untuk menghindari {t}."),
        ("wom", "ewom", "e-wom", "getok tular", "rekomendasi", "recommendation", "word-of-mouth"),
    ),
    _c(
        "brand_image",
        ("Brand image", "Citra merek"),
        "BI",
        "offer",
        (
            "The picture people have in mind when they think of the brand.",
            "Gambaran yang muncul di benak orang saat memikirkan merek ini.",
        ),
        "Keller, K. L. (1993). Conceptualizing, measuring, and managing customer-based brand equity. "
        "Journal of Marketing, 57(1), 1-22.",
        "Keller, 1993",
        [
            ("{T} has a good reputation.", "{T} punya reputasi yang baik."),
            (
                "{T} has a clear character that sets it apart.",
                "{T} punya ciri khas yang membedakannya dari yang lain.",
            ),
            (
                "When I think of {t}, good things come to mind.",
                "Saat memikirkan {t}, hal-hal baik muncul di pikiran saya.",
            ),
            ("{T} fits the kind of person I am.", "{T} cocok dengan diri saya."),
            ("People around me respect {t}.", "Orang-orang di sekitar saya menghargai {t}."),
        ],
        ("{T} has a weak image compared with others.", "Citra {t} lemah dibandingkan yang lain."),
        ("image", "citra", "citra merek", "brand", "corporate image", "citra perusahaan"),
    ),
    _c(
        "brand_awareness",
        ("Brand awareness", "Kesadaran merek"),
        "BA",
        "offer",
        (
            "How well people know the brand and how quickly it comes to mind.",
            "Seberapa kenal orang dengan merek ini dan seberapa cepat merek ini teringat.",
        ),
        "Yoo, B., Donthu, N., & Lee, S. (2000). An examination of selected marketing mix elements and brand "
        "equity. Journal of the Academy of Marketing Science, 28(2), 195-211.",
        "Yoo et al., 2000",
        [
            ("I know {t} well.", "Saya mengenal {t} dengan baik."),
            (
                "I would spot {t} easily on a busy street or shelf.",
                "Saya akan mudah melihat {t} di jalan atau rak yang ramai.",
            ),
            (
                "{T} is one of the first names I think of for this kind of product.",
                "{T} adalah salah satu nama pertama yang terpikir untuk produk seperti ini.",
            ),
            (
                "I have seen or heard about {t} many times.",
                "Saya sudah berkali-kali melihat atau mendengar tentang {t}.",
            ),
            (
                "I could explain to a friend what {t} offers.",
                "Saya bisa menjelaskan kepada teman apa yang ditawarkan {t}.",
            ),
        ],
        (
            "Before today I had hardly heard of {t}.",
            "Sebelum hari ini saya hampir tidak pernah mendengar tentang {t}.",
        ),
        ("awareness", "kesadaran merek", "brand awareness", "pengenalan merek"),
    ),
    _c(
        "purchase_intention",
        ("Purchase intention", "Niat beli"),
        "PI",
        "offer",
        (
            "How likely people are to buy in the near future.",
            "Seberapa besar kemungkinan orang membeli dalam waktu dekat.",
        ),
        "Dodds, W. B., Monroe, K. B., & Grewal, D. (1991). Effects of price, brand, and store information on "
        "buyers' product evaluations. Journal of Marketing Research, 28(3), 307-319.",
        "Dodds et al., 1991",
        [
            ("I am likely to buy from {t} soon.", "Saya kemungkinan akan segera membeli di {t}."),
            (
                "Next time I need this kind of product, I will look at {t} first.",
                "Lain kali saya butuh produk seperti ini, saya akan melihat {t} dulu.",
            ),
            (
                "I would buy from {t} if I had the money today.",
                "Saya akan membeli di {t} jika hari ini saya punya uangnya.",
            ),
            ("I am ready to try what {t} offers.", "Saya siap mencoba yang ditawarkan {t}."),
            ("Buying from {t} is part of my plans.", "Membeli di {t} termasuk dalam rencana saya."),
        ],
        ("I have no plans to buy from {t}.", "Saya tidak berencana membeli di {t}."),
        (
            "purchase intention",
            "intention to buy",
            "buying intention",
            "niat beli",
            "minat beli",
            "niat membeli",
        ),
    ),
    _c(
        "social_media_marketing",
        ("Social media marketing", "Pemasaran media sosial"),
        "SMM",
        "offer",
        (
            "How engaging, responsive and up to date the business is on social media.",
            "Seberapa menarik, tanggap dan terkini usaha ini di media sosial.",
        ),
        "Kim, A. J., & Ko, E. (2012). Do social media marketing activities enhance customer equity? An "
        "empirical study of luxury fashion brand. Journal of Business Research, 65(10), 1480-1486.",
        "Kim & Ko, 2012",
        [
            (
                "The posts of {t} on social media are fun to look at.",
                "Unggahan {t} di media sosial menyenangkan untuk dilihat.",
            ),
            (
                "{T} replies to comments and messages on social media.",
                "{T} membalas komentar dan pesan di media sosial.",
            ),
            (
                "{T} shares up-to-date news and offers on social media.",
                "{T} membagikan berita dan penawaran terbaru di media sosial.",
            ),
            (
                "The social media content of {t} speaks to my interests.",
                "Konten media sosial {t} sesuai dengan minat saya.",
            ),
            (
                "I like to share the social media posts of {t} with friends.",
                "Saya suka membagikan unggahan media sosial {t} kepada teman.",
            ),
        ],
        ("The social media accounts of {t} are dull.", "Akun media sosial {t} membosankan."),
        (
            "social media",
            "smm",
            "pemasaran media sosial",
            "media sosial",
            "social media marketing activities",
        ),
    ),
    _c(
        "perceived_usefulness",
        ("Perceived usefulness", "Persepsi kegunaan"),
        "PU",
        "tech",
        (
            "Whether people believe the technology helps them get things done.",
            "Apakah orang yakin teknologi ini membantu mereka menyelesaikan sesuatu.",
        ),
        "Davis, F. D. (1989). Perceived usefulness, perceived ease of use, and user acceptance of information "
        "technology. MIS Quarterly, 13(3), 319-340.",
        "Davis, 1989",
        [
            ("{T} saves me time in my daily tasks.", "{T} menghemat waktu saya dalam kegiatan sehari-hari."),
            (
                "{T} helps me get things done that would be hard otherwise.",
                "{T} membantu saya menyelesaikan hal yang sulit dilakukan tanpanya.",
            ),
            ("Thanks to {t}, I make fewer mistakes.", "Berkat {t}, saya lebih jarang membuat kesalahan."),
            (
                "{T} gives me what I need when I need it.",
                "{T} memberi yang saya butuhkan saat saya membutuhkannya.",
            ),
            ("My life would be harder without {t}.", "Hidup saya akan lebih repot tanpa {t}."),
        ],
        (
            "{T} adds little to what I could do before.",
            "{T} hanya menambah sedikit dari yang sudah bisa saya lakukan sebelumnya.",
        ),
        (
            "usefulness",
            "kegunaan",
            "manfaat",
            "persepsi kegunaan",
            "persepsi manfaat",
            "manfaat yang dirasakan",
        ),
    ),
    _c(
        "ease_of_use",
        ("Perceived ease of use", "Persepsi kemudahan penggunaan"),
        "EOU",
        "tech",
        (
            "Whether people find the technology easy to learn and to work with.",
            "Apakah orang merasa teknologi ini mudah dipelajari dan dipakai.",
        ),
        "Davis, F. D. (1989). Perceived usefulness, perceived ease of use, and user acceptance of information "
        "technology. MIS Quarterly, 13(3), 319-340.",
        "Davis, 1989",
        [
            ("I worked out how to use {t} quickly.", "Saya cepat paham cara memakai {t}."),
            ("The menus and buttons of {t} make sense to me.", "Menu dan tombol di {t} mudah saya pahami."),
            (
                "I seldom need help to do what I want in {t}.",
                "Saya jarang butuh bantuan untuk melakukan yang saya mau di {t}.",
            ),
            ("Using {t} takes little effort.", "Memakai {t} tidak butuh banyak usaha."),
            (
                "Even a first-time user could find their way around {t}.",
                "Bahkan pengguna baru bisa langsung memahami {t}.",
            ),
        ],
        ("{T} often confuses me.", "{T} sering membuat saya bingung."),
        ("ease of use", "kemudahan", "kemudahan penggunaan", "persepsi kemudahan", "peou"),
    ),
    _c(
        "intention_to_use",
        ("Intention to use", "Niat menggunakan"),
        "ITU",
        "tech",
        (
            "How likely people are to keep using the technology.",
            "Seberapa besar kemungkinan orang terus memakai teknologi ini.",
        ),
        "Venkatesh, V., Morris, M. G., Davis, G. B., & Davis, F. D. (2003). User acceptance of information "
        "technology: Toward a unified view. MIS Quarterly, 27(3), 425-478.",
        "Venkatesh et al., 2003",
        [
            (
                "I will keep using {t} in the coming months.",
                "Saya akan terus memakai {t} dalam beberapa bulan ke depan.",
            ),
            (
                "I expect {t} to become part of my routine.",
                "Saya kira {t} akan menjadi bagian dari kebiasaan saya.",
            ),
            (
                "If I have the chance, I will use {t} more often.",
                "Jika ada kesempatan, saya akan lebih sering memakai {t}.",
            ),
            (
                "I would choose {t} over other ways of doing the same task.",
                "Saya akan memilih {t} dibanding cara lain untuk tugas yang sama.",
            ),
            (
                "I would suggest {t} to others who need it.",
                "Saya akan menyarankan {t} kepada orang lain yang membutuhkannya.",
            ),
        ],
        ("I will probably stop using {t} soon.", "Saya mungkin akan segera berhenti memakai {t}."),
        (
            "behavioral intention",
            "behavioural intention",
            "niat menggunakan",
            "minat menggunakan",
            "niat perilaku",
            "intention",
        ),
    ),
    _c(
        "attitude",
        ("Attitude", "Sikap"),
        "ATT",
        "behavior",
        (
            "How positive or negative people feel about doing the behaviour.",
            "Seberapa positif atau negatif perasaan orang terhadap perilaku ini.",
        ),
        "Ajzen, I. (1991). The theory of planned behavior. Organizational Behavior and Human Decision "
        "Processes, 50(2), 179-211.",
        "Ajzen, 1991",
        [
            ("For me, {t} is a good idea.", "Bagi saya, {t} adalah ide yang baik."),
            ("I like the idea of {t}.", "Saya suka gagasan {t}."),
            ("{T} is a wise thing to do.", "{T} adalah hal yang bijak."),
            ("{T} feels pleasant to me.", "{T} terasa menyenangkan bagi saya."),
            ("I have a positive feeling about {t}.", "Saya punya perasaan positif tentang {t}."),
        ],
        ("{T} is a bad idea for someone like me.", "{T} adalah ide buruk bagi orang seperti saya."),
        ("sikap", "attitude toward", "attitude towards"),
    ),
    _c(
        "subjective_norm",
        ("Subjective norm", "Norma subjektif"),
        "SN",
        "behavior",
        (
            "Whether people who matter to the respondent approve of the behaviour.",
            "Apakah orang-orang yang penting bagi responden menyetujui perilaku ini.",
        ),
        "Ajzen, I. (1991). The theory of planned behavior. Organizational Behavior and Human Decision "
        "Processes, 50(2), 179-211.",
        "Ajzen, 1991",
        [
            (
                "People who matter to me approve of {t}.",
                "Orang-orang yang penting bagi saya menyetujui {t}.",
            ),
            ("My family would support me in {t}.", "Keluarga saya akan mendukung saya dalam {t}."),
            ("Most of my friends are in favour of {t}.", "Sebagian besar teman saya setuju dengan {t}."),
            (
                "People whose opinions I value encourage {t}.",
                "Orang yang pendapatnya saya hargai mendorong {t}.",
            ),
            ("In my circle, {t} is seen as normal.", "Di lingkungan saya, {t} dianggap hal yang biasa."),
        ],
        ("People close to me would frown on {t}.", "Orang-orang dekat saya tidak akan setuju dengan {t}."),
        ("norma subjektif", "social norm", "norma sosial", "subjective norms"),
    ),
    _c(
        "behavioral_control",
        ("Perceived behavioural control", "Persepsi kontrol perilaku"),
        "PBC",
        "behavior",
        (
            "Whether people feel able to do the behaviour if they want to.",
            "Apakah orang merasa mampu melakukan perilaku ini jika mereka mau.",
        ),
        "Ajzen, I. (1991). The theory of planned behavior. Organizational Behavior and Human Decision "
        "Processes, 50(2), 179-211.",
        "Ajzen, 1991",
        [
            ("{T} is up to me.", "{T} sepenuhnya tergantung pada saya."),
            (
                "I have the money and time needed for {t}.",
                "Saya punya uang dan waktu yang dibutuhkan untuk {t}.",
            ),
            ("I know enough to manage {t} on my own.", "Saya cukup tahu untuk melakukan {t} sendiri."),
            (
                "Nothing important stops me from {t}.",
                "Tidak ada hal penting yang menghalangi saya untuk {t}.",
            ),
            ("If I wanted to, I could easily start {t}.", "Jika mau, saya bisa dengan mudah mulai {t}."),
        ],
        ("{T} is hard for me to manage.", "{T} sulit saya lakukan."),
        (
            "pbc",
            "perceived behavioral control",
            "kontrol perilaku",
            "persepsi kontrol perilaku",
            "behavioural control",
        ),
    ),
    _c(
        "job_satisfaction",
        ("Job satisfaction", "Kepuasan kerja"),
        "JS",
        "org",
        (
            "How content employees are with their work, pay, colleagues and supervisor.",
            "Seberapa puas karyawan dengan pekerjaan, penghasilan, rekan dan atasannya.",
        ),
        "Spector, P. E. (1985). Measurement of human service staff satisfaction: Development of the Job "
        "Satisfaction Survey. American Journal of Community Psychology, 13(6), 693-713.",
        "Spector, 1985",
        [
            ("I enjoy the work I do at {t}.", "Saya menikmati pekerjaan saya di {t}."),
            ("I am content with what I earn at {t}.", "Saya puas dengan penghasilan saya di {t}."),
            ("I get along well with the people I work with.", "Saya akrab dengan rekan-rekan kerja saya."),
            ("My supervisor treats me well.", "Atasan saya memperlakukan saya dengan baik."),
            (
                "Overall, I am happy with my job at {t}.",
                "Secara keseluruhan, saya senang dengan pekerjaan saya di {t}.",
            ),
        ],
        ("I often wish I had a different job.", "Saya sering berharap punya pekerjaan lain."),
        ("kepuasan kerja", "job satisfaction", "work satisfaction", "kepuasan karyawan"),
    ),
    _c(
        "organizational_commitment",
        ("Organizational commitment", "Komitmen organisasi"),
        "OC",
        "org",
        (
            "How attached employees feel to the organization and how much they want to stay.",
            "Seberapa terikat karyawan dengan organisasi dan seberapa ingin mereka bertahan.",
        ),
        "Allen, N. J., & Meyer, J. P. (1990). The measurement and antecedents of affective, continuance and "
        "normative commitment to the organization. Journal of Occupational Psychology, 63(1), 1-18.",
        "Allen & Meyer, 1990",
        [
            (
                "I speak well of {t} when I am outside work.",
                "Saya membicarakan hal baik tentang {t} saat di luar kerja.",
            ),
            ("I care about what happens to {t}.", "Saya peduli pada apa yang terjadi dengan {t}."),
            (
                "I see myself staying at {t} for many years.",
                "Saya membayangkan diri saya bertahan di {t} selama bertahun-tahun.",
            ),
            (
                "When {t} does well, I feel it as my own success.",
                "Saat {t} berhasil, saya merasakannya sebagai keberhasilan saya sendiri.",
            ),
            ("I feel at home at {t}.", "Saya merasa betah di {t}."),
        ],
        ("I would leave {t} tomorrow if I could.", "Saya akan keluar dari {t} besok jika bisa."),
        (
            "commitment",
            "komitmen",
            "komitmen organisasi",
            "affective commitment",
            "komitmen afektif",
            "organisational commitment",
        ),
    ),
    _c(
        "work_engagement",
        ("Work engagement", "Keterikatan kerja"),
        "WE",
        "self",
        (
            "How much energy, interest and focus employees bring to their work.",
            "Seberapa besar tenaga, minat dan fokus yang dibawa karyawan ke pekerjaannya.",
        ),
        "Schaufeli, W. B., Bakker, A. B., & Salanova, M. (2006). The measurement of work engagement with a "
        "short questionnaire: A cross-national study. Educational and Psychological Measurement, 66(4), "
        "701-716.",
        "Schaufeli et al., 2006",
        [
            ("I start my working day with plenty of energy.", "Saya memulai hari kerja dengan penuh tenaga."),
            ("My work keeps me interested.", "Pekerjaan saya membuat saya tetap tertarik."),
            (
                "I get so absorbed in my tasks that I lose track of the hour.",
                "Saya begitu larut dalam tugas sampai lupa waktu.",
            ),
            (
                "I keep going even when a task gets difficult.",
                "Saya tetap bertahan walaupun tugas menjadi sulit.",
            ),
            ("My work gives me a sense of purpose.", "Pekerjaan saya memberi saya rasa punya tujuan."),
        ],
        (
            "I have to push myself to get through a working day.",
            "Saya harus memaksa diri untuk melewati hari kerja.",
        ),
        ("engagement", "keterikatan kerja", "employee engagement", "keterlibatan kerja", "work engagement"),
    ),
    _c(
        "turnover_intention",
        ("Turnover intention", "Niat keluar"),
        "TI",
        "org",
        (
            "How likely employees are to leave for another job.",
            "Seberapa besar kemungkinan karyawan pindah ke pekerjaan lain.",
        ),
        "Mobley, W. H., Horner, S. O., & Hollingsworth, A. T. (1978). An evaluation of precursors of hospital "
        "employee turnover. Journal of Applied Psychology, 63(4), 408-414.",
        "Mobley et al., 1978",
        [
            (
                "I am looking at job adverts from other employers.",
                "Saya melihat-lihat lowongan kerja dari perusahaan lain.",
            ),
            (
                "I have talked with friends about moving to another job.",
                "Saya pernah membicarakan pindah kerja dengan teman.",
            ),
            (
                "I expect to work somewhere else within a year.",
                "Saya memperkirakan akan bekerja di tempat lain dalam setahun.",
            ),
            (
                "If a good offer came, I would leave {t}.",
                "Jika ada tawaran bagus, saya akan keluar dari {t}.",
            ),
            (
                "I have updated my CV to apply for other jobs.",
                "Saya sudah memperbarui CV untuk melamar pekerjaan lain.",
            ),
        ],
        ("I want to stay at {t} until I retire.", "Saya ingin bertahan di {t} sampai pensiun."),
        (
            "turnover",
            "intention to leave",
            "niat keluar",
            "intensi turnover",
            "niat berpindah",
            "turnover intentions",
        ),
    ),
    _c(
        "job_performance",
        ("Job performance", "Kinerja"),
        "JP",
        "self",
        (
            "How well employees do the work their job asks of them.",
            "Seberapa baik karyawan mengerjakan tugas yang dituntut pekerjaannya.",
        ),
        "Williams, L. J., & Anderson, S. E. (1991). Job satisfaction and organizational commitment as "
        "predictors of organizational citizenship and in-role behaviors. Journal of Management, 17(3), "
        "601-617.",
        "Williams & Anderson, 1991",
        [
            ("I finish my tasks on time.", "Saya menyelesaikan tugas tepat waktu."),
            (
                "The quality of my work meets my unit's standards.",
                "Kualitas pekerjaan saya memenuhi standar unit saya.",
            ),
            ("I reach the targets set for me.", "Saya mencapai target yang ditetapkan untuk saya."),
            ("I make few errors in my work.", "Saya jarang membuat kesalahan dalam pekerjaan."),
            ("My supervisor is satisfied with my results.", "Atasan saya puas dengan hasil kerja saya."),
        ],
        ("I often fall behind on my workload.", "Saya sering tertinggal dalam menyelesaikan beban kerja."),
        (
            "performance",
            "kinerja",
            "kinerja karyawan",
            "employee performance",
            "work performance",
            "prestasi kerja",
        ),
    ),
    _c(
        "work_stress",
        ("Work stress", "Stres kerja"),
        "WS",
        "self",
        (
            "How tense and pressured employees feel because of their work.",
            "Seberapa tegang dan tertekan karyawan karena pekerjaannya.",
        ),
        "Parker, D. F., & DeCotiis, T. A. (1983). Organizational determinants of job stress. Organizational "
        "Behavior and Human Performance, 32(2), 160-177.",
        "Parker & DeCotiis, 1983",
        [
            (
                "I feel tense during most of my working day.",
                "Saya merasa tegang hampir sepanjang hari kerja.",
            ),
            ("My workload is more than I can handle.", "Beban kerja saya melebihi kemampuan saya."),
            ("I find it hard to relax after work.", "Saya sulit bersantai setelah bekerja."),
            ("Deadlines at work make me anxious.", "Tenggat waktu di tempat kerja membuat saya cemas."),
            ("Work problems keep me awake at night.", "Masalah pekerjaan membuat saya sulit tidur."),
        ],
        ("I stay calm under pressure at work.", "Saya tetap tenang di bawah tekanan kerja."),
        ("stress", "stres", "stres kerja", "job stress", "occupational stress", "tekanan kerja"),
    ),
    _c(
        "leadership",
        ("Transformational leadership", "Kepemimpinan transformasional"),
        "TL",
        "self",
        (
            "How much the leader inspires, sets an example and supports each person's growth.",
            "Seberapa jauh pemimpin menginspirasi, memberi teladan dan mendukung perkembangan setiap orang.",
        ),
        "Podsakoff, P. M., MacKenzie, S. B., Moorman, R. H., & Fetter, R. (1990). Transformational leader "
        "behaviors and their effects on followers' trust in leader, satisfaction, and organizational "
        "citizenship behaviors. The Leadership Quarterly, 1(2), 107-142.",
        "Podsakoff et al., 1990",
        [
            (
                "My leader shares a clear picture of where our team is heading.",
                "Pemimpin saya menyampaikan gambaran jelas tentang arah tim kami.",
            ),
            (
                "My leader does what they ask us to do.",
                "Pemimpin saya melakukan apa yang ia minta kami lakukan.",
            ),
            ("My leader welcomes new ideas from the team.", "Pemimpin saya menyambut ide baru dari tim."),
            (
                "My leader pays attention to my personal growth.",
                "Pemimpin saya memperhatikan perkembangan pribadi saya.",
            ),
            (
                "My leader makes me feel our work matters.",
                "Pemimpin saya membuat saya merasa pekerjaan kami penting.",
            ),
        ],
        (
            "My leader rarely explains why our work is important.",
            "Pemimpin saya jarang menjelaskan mengapa pekerjaan kami penting.",
        ),
        (
            "kepemimpinan",
            "kepemimpinan transformasional",
            "transformational leadership",
            "leader",
            "pemimpin",
        ),
    ),
    _c(
        "organizational_support",
        ("Perceived organizational support", "Persepsi dukungan organisasi"),
        "POS",
        "org",
        (
            "Whether employees feel the organization values and looks after them.",
            "Apakah karyawan merasa organisasi menghargai dan memperhatikan mereka.",
        ),
        "Eisenberger, R., Huntington, R., Hutchison, S., & Sowa, D. (1986). Perceived organizational support. "
        "Journal of Applied Psychology, 71(3), 500-507.",
        "Eisenberger et al., 1986",
        [
            (
                "{T} helps me when I have a personal problem.",
                "{T} membantu saya saat saya punya masalah pribadi.",
            ),
            ("{T} notices the effort I put in.", "{T} memperhatikan usaha yang saya berikan."),
            (
                "{T} gives me the tools I need to do my job.",
                "{T} memberi saya peralatan yang saya butuhkan untuk bekerja.",
            ),
            ("{T} listens to my opinions.", "{T} mendengarkan pendapat saya."),
            (
                "{T} would be flexible if I needed time off for a good reason.",
                "{T} akan memberi kelonggaran jika saya butuh izin dengan alasan yang baik.",
            ),
        ],
        ("{T} leaves me alone with my problems.", "{T} membiarkan saya sendirian menghadapi masalah saya."),
        (
            "pos",
            "organizational support",
            "dukungan organisasi",
            "persepsi dukungan organisasi",
            "organisational support",
        ),
    ),
    _c(
        "self_efficacy",
        ("Self-efficacy", "Efikasi diri"),
        "SE",
        "self",
        (
            "How much people believe in their own ability to handle tasks and setbacks.",
            "Seberapa yakin orang pada kemampuannya sendiri untuk menangani tugas dan hambatan.",
        ),
        "Chen, G., Gully, S. M., & Eden, D. (2001). Validation of a new general self-efficacy scale. "
        "Organizational Research Methods, 4(1), 62-83.",
        "Chen et al., 2001",
        [
            (
                "I trust my own skills to handle new tasks.",
                "Saya percaya pada kemampuan saya untuk menangani tugas baru.",
            ),
            (
                "When a plan goes wrong, I can find another way.",
                "Saat rencana gagal, saya bisa menemukan cara lain.",
            ),
            ("I learn new things quickly.", "Saya cepat mempelajari hal baru."),
            (
                "I stay confident when others doubt me.",
                "Saya tetap percaya diri saat orang lain meragukan saya.",
            ),
            (
                "I usually finish what I set out to do.",
                "Saya biasanya menyelesaikan apa yang sudah saya rencanakan.",
            ),
        ],
        ("I give up quickly when a task gets hard.", "Saya cepat menyerah saat tugas menjadi sulit."),
        ("efikasi diri", "self efficacy", "efikasi", "kepercayaan diri", "self-confidence"),
    ),
    _c(
        "motivation",
        ("Work motivation", "Motivasi kerja"),
        "MOT",
        "self",
        (
            "How much inner drive people bring to their work.",
            "Seberapa besar dorongan dari dalam diri yang dibawa orang ke pekerjaannya.",
        ),
        "Gagné, M., Forest, J., Vansteenkiste, M., Crevier-Braud, L., van den Broeck, A., Aspeli, A. K., et "
        "al. (2015). The Multidimensional Work Motivation Scale: Validation evidence in seven languages and "
        "nine countries. European Journal of Work and Organizational Psychology, 24(2), 178-196.",
        "Gagné et al., 2015",
        [
            (
                "I work hard because I find my tasks interesting.",
                "Saya bekerja keras karena tugas saya menarik.",
            ),
            (
                "I put effort into my work because it matters to me.",
                "Saya berusaha dalam pekerjaan karena pekerjaan itu penting bagi saya.",
            ),
            (
                "I look forward to the challenges my job brings.",
                "Saya menantikan tantangan yang dibawa pekerjaan saya.",
            ),
            (
                "I want to do my job well even when nobody is watching.",
                "Saya ingin bekerja dengan baik walaupun tidak ada yang mengawasi.",
            ),
            ("Reaching my work goals gives me energy.", "Mencapai tujuan kerja memberi saya semangat."),
        ],
        (
            "I do only the minimum my job requires.",
            "Saya hanya melakukan hal minimum yang dituntut pekerjaan saya.",
        ),
        ("motivasi", "motivasi kerja", "work motivation", "employee motivation", "motivasi karyawan"),
    ),
    _c(
        "compensation",
        ("Pay satisfaction", "Kepuasan kompensasi"),
        "PAY",
        "org",
        (
            "How content employees are with their pay, benefits and how pay is decided.",
            "Seberapa puas karyawan dengan gaji, tunjangan dan cara gaji ditentukan.",
        ),
        "Heneman, H. G., III, & Schwab, D. P. (1985). Pay satisfaction: Its multidimensional nature and "
        "measurement. International Journal of Psychology, 20(1), 129-141.",
        "Heneman & Schwab, 1985",
        [
            ("My salary at {t} is fair for my role.", "Gaji saya di {t} adil untuk peran saya."),
            ("The benefits at {t} meet my needs.", "Tunjangan di {t} memenuhi kebutuhan saya."),
            ("Pay at {t} rises when performance improves.", "Gaji di {t} naik saat kinerja membaik."),
            ("I understand how {t} decides on pay.", "Saya paham bagaimana {t} menentukan gaji."),
            (
                "My pay compares well with similar jobs elsewhere.",
                "Gaji saya sebanding dengan pekerjaan serupa di tempat lain.",
            ),
        ],
        ("I feel underpaid at {t}.", "Saya merasa dibayar terlalu rendah di {t}."),
        ("compensation", "kompensasi", "gaji", "pay", "salary", "pay satisfaction", "remunerasi"),
    ),
    _c(
        "organizational_culture",
        ("Organizational culture", "Budaya organisasi"),
        "CUL",
        "org",
        (
            "The shared values and ways of working in the organization.",
            "Nilai bersama dan cara kerja di dalam organisasi.",
        ),
        "Denison, D. R., & Mishra, A. K. (1995). Toward a theory of organizational culture and effectiveness. "
        "Organization Science, 6(2), 204-223.",
        "Denison & Mishra, 1995",
        [
            (
                "At {t}, people share the same core values.",
                "Di {t}, orang-orang memegang nilai inti yang sama.",
            ),
            ("At {t}, teams work together across departments.", "Di {t}, tim bekerja sama lintas bagian."),
            (
                "{T} adapts quickly when customers' needs change.",
                "{T} cepat menyesuaikan diri saat kebutuhan pelanggan berubah.",
            ),
            (
                "Everyone at {t} knows where the organization is heading.",
                "Semua orang di {t} tahu ke mana arah organisasi.",
            ),
            (
                "At {t}, staff are trusted to make decisions in their own work.",
                "Di {t}, karyawan dipercaya mengambil keputusan dalam pekerjaannya.",
            ),
        ],
        (
            "At {t}, each department works only for itself.",
            "Di {t}, setiap bagian hanya bekerja untuk dirinya sendiri.",
        ),
        (
            "culture",
            "budaya",
            "budaya organisasi",
            "corporate culture",
            "budaya perusahaan",
            "organisational culture",
        ),
    ),
)

BY_KEY: dict[str, Construct] = {c.key: c for c in CONSTRUCTS}


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").replace("-", " ").split())


#: Every name and alias (normalised) mapped to its construct key.
LOOKUP: dict[str, str] = {}
for _con in CONSTRUCTS:
    for _word in (_con.key, _con.name[0], _con.name[1], *_con.aliases):
        LOOKUP.setdefault(_norm(_word), _con.key)


def find(name: str) -> Construct | None:
    """The construct a student's name refers to (English or Indonesian, any case), or None."""
    return BY_KEY.get(LOOKUP.get(_norm(name), ""))


def fill(template: str, target: str) -> str:
    """Put the target into an item: ``{t}`` as given, ``{T}`` with a capital first letter."""
    cap = target[:1].upper() + target[1:]
    return template.replace("{T}", cap).replace("{t}", target)
