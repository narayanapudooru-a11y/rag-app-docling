import inspect
from docling.document_converter import DocumentConverter

print('DocumentConverter:', DocumentConverter)
print('Signature:', inspect.signature(DocumentConverter))
print('Doc:', DocumentConverter.__doc__)
print('Has convert:', hasattr(DocumentConverter, 'convert'))
print('Convert signature:', inspect.signature(DocumentConverter.convert))
print('Attributes:')
for k in dir(DocumentConverter):
    if 'option' in k.lower() or 'plugin' in k.lower() or k.startswith('is_'):
        print(k)
