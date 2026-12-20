"""Unit tests for Russian text normalization and chunking."""

from __future__ import annotations

import unittest

from voice_over.normalize import (
    chunk_text,
    has_speakable_text,
    int_to_russian,
    normalize_text,
    transliterate_latin_word,
)


class TestIntToRussian(unittest.TestCase):
    def test_basic_numbers(self) -> None:
        self.assertEqual(int_to_russian(0), "ноль")
        self.assertEqual(int_to_russian(1), "один")
        self.assertEqual(int_to_russian(1, feminine=True), "одна")
        self.assertEqual(int_to_russian(2, feminine=True), "две")
        self.assertEqual(int_to_russian(11), "одиннадцать")
        self.assertEqual(int_to_russian(19), "девятнадцать")
        self.assertEqual(int_to_russian(21), "двадцать один")
        self.assertEqual(int_to_russian(105), "сто пять")
        self.assertEqual(int_to_russian(999), "девятьсот девяносто девять")

    def test_scales_and_gender(self) -> None:
        self.assertEqual(int_to_russian(1000), "одна тысяча")
        self.assertEqual(int_to_russian(2000), "две тысячи")
        self.assertEqual(int_to_russian(5000), "пять тысяч")
        self.assertEqual(int_to_russian(21000), "двадцать одна тысяча")
        self.assertEqual(int_to_russian(1_000_000), "один миллион")
        self.assertEqual(int_to_russian(2_000_000), "два миллиона")
        self.assertEqual(int_to_russian(5_000_000), "пять миллионов")
        self.assertEqual(int_to_russian(2026), "две тысячи двадцать шесть")

    def test_negative_and_huge(self) -> None:
        self.assertEqual(int_to_russian(-5), "минус пять")
        huge = 10**16 + 7
        spoken = int_to_russian(huge)
        self.assertIn("один", spoken)
        self.assertIn("семь", spoken)


class TestNormalizeText(unittest.TestCase):
    def test_preserves_silero_stress_mark(self) -> None:
        res = normalize_text("В зам+ок вошла м+ука.")
        self.assertIn("зам+ок", res)
        self.assertIn("м+ука", res)

    def test_plus_operator_not_confused_with_stress(self) -> None:
        res = normalize_text("2 + 2 = 4")
        self.assertEqual(res, "два плюс два равно четыре")

    def test_negative_vs_hyphenated_words(self) -> None:
        res = normalize_text("Из-за погоды в Санкт-Петербурге -5°C.")
        self.assertIn("Из-за", res)
        self.assertIn("Санкт-Петербурге", res)
        self.assertIn("минус пять градусов Цельсия", res)

    def test_decimals_and_versions(self) -> None:
        self.assertEqual(normalize_text("0.5"), "ноль целых пять десятых")
        self.assertEqual(normalize_text("1.1"), "одна целая одна десятая")
        self.assertEqual(normalize_text("2.02"), "две целых две сотых")
        self.assertEqual(normalize_text("3,14"), "три целых четырнадцать сотых")
        self.assertEqual(
            normalize_text("3.14.10"),
            "три точка четырнадцать точка десять",
        )

    def test_percentages_and_symbols(self) -> None:
        self.assertEqual(normalize_text("1%"), "один процент")
        self.assertEqual(normalize_text("2%"), "два процента")
        self.assertEqual(normalize_text("5%"), "пять процентов")
        self.assertEqual(normalize_text("11%"), "одиннадцать процентов")
        self.assertEqual(normalize_text("21%"), "двадцать один процент")
        self.assertIn("номер пять", normalize_text("№5"))
        self.assertIn("сто рублей", normalize_text("100₽"))

    def test_leading_zeros(self) -> None:
        self.assertEqual(normalize_text("007"), "ноль ноль семь")
        self.assertEqual(normalize_text("09:05"), "ноль девять: ноль пять")

    def test_latin_transliteration(self) -> None:
        self.assertEqual(transliterate_latin_word("Python"), "пайтон")
        self.assertEqual(transliterate_latin_word("Linux"), "линукс")
        self.assertTrue(has_speakable_text(normalize_text("Python 3.14")))
        self.assertEqual(transliterate_latin_word("city"), "сити")
        self.assertEqual(transliterate_latin_word("machine"), "мачине")

    def test_empty_and_unspeakable(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertFalse(has_speakable_text(normalize_text("   ... !!! ???   ")))
        self.assertFalse(has_speakable_text(normalize_text("😀🎉")))

    def test_space_separated_thousands(self) -> None:
        self.assertEqual(normalize_text("100 000"), "сто тысяч")
        self.assertEqual(normalize_text("1 000 000 рублей"), "один миллион рублей")
        self.assertEqual(normalize_text("-10 000"), "минус десять тысяч")

    def test_currencies_degrees_and_units_agreement(self) -> None:
        self.assertEqual(normalize_text("$1"), "один доллар")
        self.assertEqual(normalize_text("$2"), "два доллара")
        self.assertEqual(normalize_text("$100"), "сто долларов")
        self.assertEqual(normalize_text("-$100"), "минус сто долларов")
        self.assertEqual(normalize_text("-€50"), "минус пятьдесят евро")
        self.assertEqual(normalize_text("-₽250"), "минус двести пятьдесят рублей")
        self.assertEqual(normalize_text("-$1.5"), "минус одна целая пять десятых доллара")
        self.assertEqual(
            normalize_text("Цена -$100, скидка -20%."),
            "Цена минус сто долларов, скидка минус двадцать процентов.",
        )
        self.assertEqual(normalize_text("Цена $100."), "Цена сто долларов.")
        self.assertEqual(
            normalize_text("Цена €50.50. Итог ₽250."),
            "Цена пятьдесят целых пятьдесят сотых евро. Итог двести пятьдесят рублей.",
        )
        self.assertEqual(normalize_text("€50"), "пятьдесят евро")
        self.assertEqual(normalize_text("1₽"), "один рубль")
        self.assertEqual(normalize_text("2₽"), "два рубля")
        self.assertEqual(normalize_text("250 руб., доставка"), "двести пятьдесят рублей, доставка")
        self.assertEqual(normalize_text("1°C"), "один градус Цельсия")
        self.assertEqual(normalize_text("2°C"), "два градуса Цельсия")
        self.assertEqual(normalize_text("-1°C"), "минус один градус Цельсия")
        self.assertEqual(normalize_text("+3°C"), "плюс три градуса Цельсия")
        self.assertEqual(normalize_text("36.6°C"), "тридцать шесть целых шесть десятых градуса Цельсия")
        self.assertEqual(normalize_text("5кг"), "пять килограммов")
        self.assertEqual(normalize_text("100м"), "сто метров")
        self.assertEqual(normalize_text("500мл"), "пятьсот миллилитров")
        self.assertEqual(normalize_text("60км/ч"), "шестьдесят километров в час")
        self.assertEqual(normalize_text("500 гб"), "пятьсот гигабайт")
        self.assertEqual(normalize_text("100 мб"), "сто мегабайт")
        self.assertEqual(normalize_text("64 кб"), "шестьдесят четыре килобайта")
        self.assertEqual(normalize_text("48 кгц"), "сорок восемь килогерц")
        self.assertEqual(normalize_text("48000 гц"), "сорок восемь тысяч герц")
        self.assertEqual(normalize_text("100 метров и 100 миллионов"), "сто метров и сто миллионов")

    def test_alnum_tech_glued_digits_roman_and_abbrevs(self) -> None:
        self.assertEqual(normalize_text("MP3"), "эм пэ три")
        self.assertEqual(normalize_text("3D"), "три дэ")
        self.assertEqual(normalize_text("Python3"), "пайтон три")
        self.assertEqual(normalize_text("2026г."), "две тысячи двадцать шесть год")
        self.assertEqual(normalize_text("100x200"), "сто на двести")
        self.assertEqual(normalize_text("2+а = 4"), "два плюс а равно четыре")
        self.assertEqual(normalize_text("XXI век, глава IV, Пётр I"), "двадцать один век, глава четыре, Пётр один")
        self.assertEqual(normalize_text("и т.д., и т.п., т.е., и др."), "и так далее, и тому подобное, то есть, и другие")


class TestChunkText(unittest.TestCase):
    def test_merges_short_sentences_and_tracks_paragraph_pauses(self) -> None:
        text = "Привет! Как дела?\n\nВторой абзац."
        chunks = chunk_text(text, max_chars=200, sentence_pause=0.15, paragraph_pause=0.35)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0], ("Привет! Как дела?", 0.35))
        self.assertEqual(chunks[1], ("Второй абзац.", 0.0))

    def test_splits_long_text_under_max_chars(self) -> None:
        long_text = " ".join(f"Предложение номер {i} с текстом." for i in range(60))
        normalized = normalize_text(long_text)
        chunks = chunk_text(normalized, max_chars=200)
        self.assertGreater(len(chunks), 3)
        for piece, pause in chunks:
            self.assertLessEqual(len(piece), 200)
            self.assertTrue(has_speakable_text(piece))
            self.assertGreaterEqual(pause, 0.0)
        self.assertEqual(chunks[-1][1], 0.0)

    def test_splits_single_huge_word_without_crashing(self) -> None:
        huge_word = "а" * 120
        chunks = chunk_text(huge_word, max_chars=50)
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(c for c, _ in chunks), huge_word)

    def test_invalid_max_chars_raises(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("Привет", max_chars=5)


if __name__ == "__main__":
    unittest.main()
