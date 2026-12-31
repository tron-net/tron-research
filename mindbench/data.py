"""Text fixtures for supervision and evaluation. No model-side callbacks."""
import string


def fresh(rng, held):
    while True:
        name = ''.join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 8))).capitalize()
        if sum(name.encode()) % 2 == held:
            return name


def memory(codec, rng, noise, gap, held=False, separate=False):
    person, place = fresh(rng, held), fresh(rng, held)
    if rng.randrange(2):
        answer = person
        if held:
            tell = rng.choice(('At birth I was named {}.', 'Everyone addresses me as {}.'))
            ask = rng.choice(('How should you address me?', 'Which name did I give you?'))
        else:
            tell = rng.choice(('My name is {}.', 'Call me {}.', 'I go by {}.',
                               'Please remember my name, {}.', 'Hi, I am {}.'))
            ask = rng.choice(("What's my name?", 'What do you call me?',
                              'Can you repeat my name?', 'Who am I?'))
        fact = tell.format(person)
    else:
        answer = place
        if held:
            tell = rng.choice(('{} put down roots in {}.', 'Address mail for {} to {}.'))
            ask = rng.choice(('Where is {} settled?', 'Which town is home to {}?'))
        else:
            tell = rng.choice(('{} lives in {}.', '{} moved to {}.', '{} is based in {}.',
                               '{} calls {} home.', 'These days {} lives in {}.'))
            ask = rng.choice(('Where does {} live?', 'What town is {} in?',
                              'Where is {} based?', 'Where does {} call home?'))
        fact = tell.format(person, place)
        ask = ask.format(person)
    if separate:
        return fact, codec.prompt(ask), codec.reply(answer)
    start = rng.randrange(len(noise)-gap)
    prompt = (codec.encode('User: '+fact+'\n') + noise[start:start+gap]
              + codec.encode('\n'+ask+'\nTron:'))
    return prompt, codec.reply(answer)


def probes():
    yield from (
        ('Hello!',), ('How are you?',), ('Hi, can we talk?',),
        ('What is two plus three?',), ('What color is the sky?',),
        ('Which planet do we live on?',), ('What is a cat?',),
        ('Why does rain fall?',), ('Explain gravity simply.',),
        ('How does a seed grow?',), ('Why is ice cold?',),
        ('What is a computer?',), ('What is a star?',),
        ('Tell me a short story.',), ('How do I make tea?',),
        ('My name is Misbah.', "What's my name?"),
        ('Please call me Tavi.', 'What is snow?', 'What is my name?'),
        ('I am Lior.', 'What did I say my name was?'),
        ('Jori lives in Mave.', 'Where does Jori live?'),
        ('Hello, my name is Kim.', 'What is a tree?', 'Who am I?'),
    )
