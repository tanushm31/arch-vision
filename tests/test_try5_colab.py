"""Exercise the notebook adapters offline with synthetic content."""
import base64
import html
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from prepare_room import SUPPORTED


class ColabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = json.loads((ROOT/'notebooks/archvision_colab.ipynb').read_text())
        cls.code = [''.join(c['source']) for c in cls.book['cells'] if c['cell_type']=='code']

    def adapter(self, name):
        source = next(s for s in self.code if 'def '+name+'(' in s)
        namespace = dict(globals())
        import ast
        tree = ast.parse(source)
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name]
        exec(compile(tree, 'notebook', 'exec'), namespace)
        return namespace[name]

    def test_clean_book(self):
        self.assertEqual(self.book['metadata']['accelerator'], 'GPU')
        self.assertTrue(self.book['metadata']['colab']['private_outputs'])
        for cell in self.book['cells']:
            self.assertFalse(cell.get('outputs'))
        for source in self.code:
            compile(source, 'notebook', 'exec')

    def test_photos_only(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for name in ['b.png','a.jpg','nested/a.jpg','__MACOSX/x.jpg','../outside.jpg','mask.json']:
                archive.writestr(name, name.encode())
        stage = self.adapter('stage')
        with TemporaryDirectory() as d:
            folder = stage({'room.zip':stream.getvalue()}, Path(d))
            self.assertEqual([p.read_bytes() for p in sorted(folder.iterdir())],
                             [b'a.jpg',b'b.png',b'nested/a.jpg'])
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            stage({'a.jpg':b'one','b.png':b'two'}, Path(d))

    def test_rescaled_marks(self):
        stream = io.BytesIO()
        Image.new('RGB',(960,640)).save(stream,format='JPEG')
        image = 'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()
        marks = [{'ends':[[20,40],[960,640]]}]
        data = dict(images=[dict(photo=image,name='one')],variants=dict(full=dict(
            views=[dict(items=[dict(marks=marks)])])))
        frame = self.adapter('inline_viewer')('const data='+json.dumps(data)+',more')
        decoded = html.unescape(frame).split('const data=')[1]
        result, _ = json.JSONDecoder().raw_decode(decoded)
        item = result['variants']['full']['views'][0]['items'][0]
        self.assertEqual(item['marks'][0]['ends'], [[10,20],[480,320]])
