"""Messages FT8 / FT4 de 77 bits : tous les types, vérifiés contre WSJT-X.

Les vecteurs ci-dessous sont des sorties de l'outil ft8code de WSJT-X (message, type, symboles émis),
publiées avec le projet ft8play ; les 77 bits sont tirés des 79 symboles.  Pour chaque vecteur, le
dépaquetage de RadioLab doit rendre exactement le même texte.
"""
import pytest

from radiolab.dsp import ft8_unpack as u

# (type i3.n3, texte affiché par WSJT-X, les 77 bits)
VECTORS = [
    ("0.0", "TNX BOB 73 GL", 0x0C7DB9DC5495C0FEA000),
    ("0.1", "K1ABC RR73; W9XYZ <KH1/KH7Z> -08", 0x0137BC6A185277064AC8),
    ("0.0", "PA9XYZ 590003", 0x0AB9DDE9B01AFB5EF680),
    ("0.0", "G4ABC/P R 570", 0x06FE2AF0D83500E5FA40),
    ("0.3", "K1ABC W9XYZ 6A WI", 0x0137BC6A185277051318),
    ("0.4", "W9XYZ K1ABC R 17B EMA", 0x01852770137BC6B022E0),
    ("0.5", "123456789ABCDEF012", 0x048D159E26AF37BC04A8),
    ("0.6", "AA9GO EM66 33", 0x0A4B4CF6844940000030),
    ("1", "CQ K1ABC FN42", 0x0000000409BDE3514331),
    ("1", "K1ABC W9XYZ EN37", 0x0137BC6A0C293B810AC9),
    ("1", "W9XYZ K1ABC -11", 0x0185277009BDE353F541),
    ("1", "K1ABC W9XYZ R-09", 0x0137BC6A0C293B87F551),
    ("1", "W9XYZ K1ABC RRR", 0x0185277009BDE353F491),
    ("1", "K1ABC W9XYZ 73", 0x0137BC6A0C293B83F4A1),
    ("1", "K1ABC W9XYZ RR73", 0x0137BC6A0C293B83F3A9),
    ("1", "CQ FD K1ABC FN42", 0x0000092209BDE3514331),
    ("1", "CQ TEST K1ABC/R FN42", 0x000C2BF209BDE3594331),
    ("1", "K1ABC/R W9XYZ EN37", 0x0137BC6B0C293B810AC9),
    ("1", "W9XYZ K1ABC/R R FN42", 0x0185277009BDE35D4331),
    ("1", "K1ABC/R W9XYZ RR73", 0x0137BC6B0C293B83F3A9),
    ("1", "CQ TEST K1ABC FN42", 0x000C2BF209BDE3514331),
    ("1", "W9XYZ <PJ4/K1ABC> -11", 0x018527700352B0A3F541),
    ("1", "<PJ4/K1ABC> W9XYZ R-09", 0x006A56140C293B87F551),
    ("1", "CQ W9XYZ EN37", 0x000000040C293B810AC9),
    ("1", "<YW18FIFA> W9XYZ -11", 0x005685580C293B83F541),
    ("1", "W9XYZ <YW18FIFA> R-09", 0x0185277002B42AC7F551),
    ("1", "<YW18FIFA> KA1ABC", 0x0056855895C65213F489),
    ("1", "KA1ABC <YW18FIFA> -11", 0x12B8CA4202B42AC3F541),
    ("1", "<YW18FIFA> KA1ABC R-17", 0x0056855895C65217F511),
    ("1", "<YW18FIFA> KA1ABC 73", 0x0056855895C65213F4A1),
    ("2", "CQ G4ABC/P IO91", 0x00000004090C1669F09A),
    ("2", "G4ABC/P PA9XYZ JO22", 0x012182CDB7BAC54226B2),
    ("2", "PA9XYZ G4ABC/P RR73", 0x16F758A8090C166BF3AA),
    ("3", "K1ABC W9XYZ 579 WI", 0x009BDE350C293B85FB8B),
    ("3", "W9XYZ K1ABC R 589 MA", 0x00C293B809BDE35EFAAB),
    ("3", "K1ABC KA0DEF 559 MO", 0x009BDE3595C211D3FACB),
    ("3", "TU; KA0DEF K1ABC R 569 MA", 0x195C211D09BDE35CFAAB),
    ("3", "KA1ABC G3AAA 529 0013", 0x095C652109074660006B),
    ("3", "TU; G3AAA K1ABC R 559 MA", 0x1090746609BDE35BFAAB),
    ("4", "CQ KH1/KH7Z", 0x064C00011E0D19D8120C),
    ("4", "CQ PJ4/K1ABC", 0x0AD6003474623954008C),
    ("4", "PJ4/K1ABC <W9XYZ>", 0x1E6200347462395400C4),
    ("4", "<W9XYZ> PJ4/K1ABC RRR", 0x1E620034746239540094),
    ("4", "PJ4/K1ABC <W9XYZ> 73", 0x1E6200347462395400F4),
    ("4", "<W9XYZ> YW18FIFA", 0x1E620001DDC73F561384),
    ("4", "YW18FIFA <W9XYZ> RRR", 0x1E620001DDC73F5613D4),
    ("4", "<W9XYZ> YW18FIFA 73", 0x1E620001DDC73F5613B4),
    ("4", "CQ YW18FIFA", 0x05E20001DDC73F56138C),
    ("4", "<KA1ABC> YW18FIFA RR73", 0x05A60001DDC73F5613A4),
    ("5", "<G4ABC> <PA9XYZ> R 570007 JO22DB", 0x055B0F62FE8074D70E4D),
]
HEARD = ("KH1/KH7Z", "PJ4/K1ABC", "YW18FIFA", "G4ABC", "PA9XYZ", "WA9XYZ")     # indicatifs « déjà entendus » (condensés)


def bits_of(value):
    return [(value >> (76 - k)) & 1 for k in range(77)]


@pytest.fixture(autouse=True)
def fresh_hash_tables():
    u.forget_calls()
    yield
    u.forget_calls()


def test_all_message_types_match_wsjtx():
    for call in HEARD:
        u.remember(call)
    kinds = set()
    for kind, text, value in VECTORS:
        assert u.unpack_ft8(bits_of(value)) == text, (kind, text)
        kinds.add(kind)
    assert kinds == {"0.0", "0.1", "0.3", "0.4", "0.5", "0.6", "1", "2", "3", "4", "5"} and len(VECTORS) >= 45


def test_contest_messages():
    texts = dict((text, value) for _, text, value in VECTORS)
    for text in ("K1ABC W9XYZ 6A WI", "W9XYZ K1ABC R 17B EMA",                   # Field Day : 6 émetteurs, puis 17 (n3 = 4)
                 "K1ABC W9XYZ 579 WI", "TU; KA0DEF K1ABC R 569 MA", "KA1ABC G3AAA 529 0013",     # concours RTTY
                 "AA9GO EM66 33"):
        assert u.unpack_ft8(bits_of(texts[text])) == text
    eu = texts["<G4ABC> <PA9XYZ> R 570007 JO22DB"]
    assert u.unpack_ft8(bits_of(eu)) == "<...> <...> R 570007 JO22DB"             # indicatifs jamais entendus : comme WSJT-X
    u.remember("PA9XYZ")
    assert u.unpack_ft8(bits_of(eu)) == "<...> <PA9XYZ> R 570007 JO22DB"
    u.remember("G4ABC")
    assert u.unpack_ft8(bits_of(eu)) == "<G4ABC> <PA9XYZ> R 570007 JO22DB"
    assert len(u.SECTIONS) == 86 and u.SECTIONS[0] == "AB" and u.SECTIONS[-1] == "NB" and u.SECTIONS[10] == "EMA"
    assert len(u.MULTIPLIERS) == 171 and u.MULTIPLIERS[20] == "MA" and u.MULTIPLIERS[-1] == "X99"
    assert u.to_grid6(0) == "AA00AA" and u.to_grid6(18 * 18 * 10 * 10 * 24 * 24 - 1) == "RR99XX" and u.to_grid6(1 << 25) is None


def test_contest_messages_reject_invalid_fields():
    texts = dict((text, value) for _, text, value in VECTORS)
    fd = texts["K1ABC W9XYZ 6A WI"]
    assert u.unpack_ft8(bits_of((fd & ~(0x7F << 6)) | (0 << 6))) is None           # section 0 : n'existe pas
    assert u.unpack_ft8(bits_of((fd & ~(0x7F << 6)) | (87 << 6))) is None          # section 87 : n'existe pas
    assert u.unpack_ft8(bits_of((fd & ~(0x7F << 6)) | (86 << 6))).endswith(" 6A NB")
    assert u.unpack_ft8(bits_of(fd & ~(0xFFFFFFF << 49) | (2 << 49))) is None      # « CQ » à la place d'un indicatif
    ru = texts["K1ABC W9XYZ 579 WI"]
    for nexch, expected in ((0, None), (8000, None), (8172, None), (7999, "7999"), (8001, "AL"), (8171, "X99")):
        got = u.unpack_ft8(bits_of((ru & ~(0x1FFF << 3)) | (nexch << 3)))
        assert (got is None) if expected is None else got.endswith(" 579 " + expected), (nexch, got)
    eu = texts["<G4ABC> <PA9XYZ> R 570007 JO22DB"]
    assert u.unpack_ft8(bits_of(eu | (0x1FFFFFF << 3))) is None                    # locator hors limites
    assert u.unpack_ft8(bits_of((fd & ~(7 << 3)) | (2 << 3))) is None              # i3 = 0, n3 = 2 : non défini
    assert u.unpack_ft8(bits_of((fd & ~7) | 6)) is None and u.unpack_ft8(bits_of(fd | 7)) is None   # i3 = 6, 7 : non définis
