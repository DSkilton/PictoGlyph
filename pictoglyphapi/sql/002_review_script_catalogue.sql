BEGIN;
INSERT INTO public.script(script_key,name) VALUES
    ('egyptian-hieratic','Egyptian hieratic'),
    ('maya','Maya'),
    ('brahmi','Brahmi'),
    ('tibetan','Tibetan'),
    ('prachalit','Prachalit'),
    ('tamil-brahmi','Tamil Brahmi')
ON CONFLICT (script_key) DO NOTHING;
COMMIT;
