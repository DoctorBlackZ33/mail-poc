import json
import unittest
from email.message import EmailMessage

from mail_qa import MailQAError, chunk_body, parse_eml, parse_model_answer


class MailTests(unittest.TestCase):
    def test_multipart_alternative_uses_plain_body_not_attachment(self):
        message = EmailMessage()
        message['Subject'] = 'A venue update'
        message['X-Date-Synthetic'] = 'true'
        message.set_content('Meet at gate seven.')
        message.add_alternative('<p>Alternate copy</p>', subtype='html')
        message.add_attachment('Meet at gate three.', filename='old-plan.txt')

        parsed = parse_eml(message.as_bytes(), 'example.eml')
        self.assertEqual(parsed.body.strip(), 'Meet at gate seven.')
        self.assertTrue(parsed.synthetic_date)

    def test_html_only_mail_keeps_text_not_script_or_attachment(self):
        message = EmailMessage()
        message.set_content(
            '<style>.css-secret {display:none}</style>'
            '<p>Besprechung&nbsp;in Raum B-17.</p><script>script-secret</script>',
            subtype='html',
        )
        message.add_attachment('Room A-99', filename='unrelated.txt')

        body = parse_eml(message.as_bytes(), 'html.eml').body
        self.assertIn('Besprechung in Raum B-17.', ' '.join(body.split()))
        self.assertNotIn('secret', body)
        self.assertNotIn('A-99', body)

    def test_chunking_retains_evidence_beyond_the_first_window(self):
        body = 'Opening fact.\n' + 'A long quoted email line.\n' * 500 + 'Final gate is B-17.'
        chunks = chunk_body(body)
        self.assertIn('Opening fact.', chunks[0])
        self.assertIn('Final gate is B-17.', chunks[-1])
        self.assertFalse(any('Final gate is B-17.' in chunk for chunk in chunks[:1]))


class CitationTests(unittest.TestCase):
    def test_answer_preserves_the_valid_source_selection(self):
        content = json.dumps({'answer': 'They depart at 14:25.', 'sources': [2]})
        self.assertEqual(parse_model_answer(content, 2), ('They depart at 14:25.', [2]))

    def test_refuses_uncited_or_out_of_range_claim(self):
        for sources in ([], [0], [3], [True], [[1]]):
            with self.subTest(sources=sources), self.assertRaises(MailQAError):
                content = json.dumps({'answer': 'They depart at 14:25.', 'sources': sources})
                parse_model_answer(content, 2)

    def test_abstention_produces_no_citations(self):
        for sources in ([], [[1], [2], [3]]):
            with self.subTest(sources=sources):
                content = json.dumps({'answer': None, 'sources': sources})
                self.assertEqual(parse_model_answer(content, 3), (None, []))
