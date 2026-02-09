# Face Recognition System - Event Photo Search

Sistema de reconhecimento facial para encontrar fotos de pessoas em eventos.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

### 1. Indexar fotos do evento

Adicione as fotos do evento na pasta `event_photos/` e execute:

```bash
python main.py index
```

### 2. Buscar uma pessoa

Adicione uma foto da pessoa na pasta `query_photos/` e execute:

```bash
python main.py search query_photos/foto.jpg
```

### Comandos disponíveis

```bash
python main.py help       # Ajuda
python main.py index      # Indexar fotos
python main.py search <foto>  # Buscar pessoa
python main.py stats      # Estatísticas
```

## Estrutura do Projeto

```
├── main.py                      # CLI principal
├── src/
│   ├── config.py               # Configurações
│   ├── index_photos.py         # Script de indexação
│   ├── search_person.py        # Script de busca
│   └── services/
│       ├── face_service.py     # InspireFace wrapper
│       └── database_service.py # Milvus wrapper
├── event_photos/               # Fotos do evento
├── query_photos/               # Fotos para busca
└── face_recognition.db         # Database Milvus
```

## Tecnologias

- **InspireFace**: Detecção e extração de embeddings faciais
- **Milvus Lite**: Banco de dados vetorial para busca por similaridade
- **OpenCV**: Processamento de imagens
