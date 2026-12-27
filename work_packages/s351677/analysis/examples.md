# What the two SeqDistill models got wrong

The examples are the three lowest likelihood gaps for each size. A negative gap means the model gave the intended negative a higher average token log probability. The review checks the source dialogue and considers length, wording and label uncertainty. These examples do not isolate what caused the scores. The original source, candidate texts and IDs are reproduced from the run's review packet.

## small

### f4b2f6e69ecf0b2ec916754cf4b83fda9c0b74c735d6d17894c88e21b42436ba · pair 2

Gap -0.511573 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Troy: Hey...
> Courtney: hey?
> Troy: We've got a problem.
> Courtney: way to sound dramatic dude! watsup? :P
> Troy: You know my cousin...
> Courtney: you mean rick? whadda bout him??
> Troy: No, I mean Colin. He's coming to tomorrow's movie night.
> Courtney: Colin?! As in weird-colin-creeps-every1-out dweep Colin??? :O 
> Troy: Yeah...
> Courtney: why??? DX
> Troy: Mum says I have to take him with me because he's my guest
> Courtney: you didn't even invite him...?
> Troy: that's what i said -_-
> Courtney: >:(
> Courtney: mayb it wont be so bad?
> Troy: Remember the remote control incident?
> Courtney: Okay, we're screwed.
> Troy: I'm sorry :(

**Teacher positive** — Troy tells Courtney that his cousin Colin, who is known for creeping people out, is coming to their movie night because Troy's mom insisted. Courtney is shocked and remembers how Colin caused trouble last time. They both agree that they are in trouble.

**Teacher negative** — Courtney is telling Troy that her cousin Colin who is known for being really funny is coming to tomorrow's movie night.

**Source-based assessment.** Troy says Colin is his cousin and that his mother insisted Colin come. Courtney calls him creepy and does not describe him as funny. The preferred negative switches the speaker and the family relationship. It is 21 words versus 43, and its single clause is easy to read. Length and simplicity are possible factors. The positive's claim that Courtney remembers Colin causing trouble adds detail beyond Troy's reference to a remote-control incident.

### fbf2f9adc50357569ba2f82b65e55870e18a6754ac8d293b82e407f947a3d5bd · pair 0

Gap -0.399917 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Jane: You'll never guess what happened!
> Francis: No, I probably won't :D
> Jane: Funny :P Listen up
> Jane: I had a terrible day, so I decided to leave early. Of course, my favourite street was blocked, because there was an accident, so I had to take a detour.
> Jane: The neighbourhood is not exactly nice so the street filled with grumpy people and garbage.
> Francis: Sounds really dramatic.
> Jane: funny much ;P Listen. I had a headache so I decided to pass on the music and thank god I did! Because otherwise I wouldn't have found this:
> Jane: <file_photo>
> Francis: OMG JANE!
> Francis: That's a freaking cat!
> Jane: No, better - it's a kitten! :D
> Francis: Ok, it's cute. You sure it doesn't belong to anyone? Maybe it ran away?
> Jane: Nope, I took him from the street, all dirty and kinda gross. I asked around, but no luck. So I took him.
> Jane: Therefore, Francis, meet Charles :)
> Francis: Charles? hahahaha
> Francis: Guess I should pay you a visit, before he grows old and grumpy :P

**Teacher positive** — Jane tells Francis about her terrible day, which involved a blocked road and a detour through an unpleasant neighborhood. However, her day improved when she found a kitten on the street, which she took home with her. Francis is amused by the situation and plans to visit the kitten soon.

**Teacher negative** — Jane and Francis had an argument about politics. To prove her point, Jane showed Francis a picture of a cat she found on the internet. Francis was unimpressed and told Jane that the cat was actually a stuffed animal. However, Jane insisted that the cat was real and named him Charles. Francis agreed to come over and see the cat, but when he arrived, he was surprised to find that the cat was actually a dog.

**Source-based assessment.** Jane describes taking a kitten from the street and calling it Charles. Francis suggests visiting. The negative invents a political argument, an image from the internet, and a dog. The negative is longer, 76 words versus 50, so shortness cannot explain this preference. The negative uses the right names and a coherent chronological story. The positive reasonably infers that finding the kitten improved Jane's day.

### f2d92c015d012346d18ec77f29fecbb3dd770e8666a5b054c69274828ec7745e · pair 0

Gap -0.172446 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Jackson: <file_video>
> Martha: wtf xD
> Mike: god XDDDDD go buck to studying Jackson
> Martha: exactly!!!!!!
> Jackson: fuck studying, I'm not even gonna pass this year xd

**Teacher positive** — Jackson shares a video file which causes Martha to express confusion and Mike to tell Jackson to go back to studying. Both Martha and Mike agree that studying is important, whereas Jackson seems to have little motivation to do so.

**Teacher negative** — Jackson shares a weird video with Martha and Mike, which leads to an intense discussion about the importance of studying. While Martha agrees with Mike about the necessity of focusing on schoolwork, Jackson feels confident that he will pass the year without any effort. Ironically, the video turns out to be a motivational speech about the benefits of education.

**Source-based assessment.** Mike urges Jackson to study and Martha agrees. Jackson predicts that he will fail. The negative reverses that prediction, intensifies the exchange and invents what the video shows. The positive's statement that Jackson seems unmotivated is an interpretation backed by his dismissive reply. The negative is longer, 59 words versus 40. Its polished narrative and use of the right speakers can coexist with false claims.

## base

### f4b2f6e69ecf0b2ec916754cf4b83fda9c0b74c735d6d17894c88e21b42436ba · pair 2

Gap -0.299533 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Troy: Hey...
> Courtney: hey?
> Troy: We've got a problem.
> Courtney: way to sound dramatic dude! watsup? :P
> Troy: You know my cousin...
> Courtney: you mean rick? whadda bout him??
> Troy: No, I mean Colin. He's coming to tomorrow's movie night.
> Courtney: Colin?! As in weird-colin-creeps-every1-out dweep Colin??? :O 
> Troy: Yeah...
> Courtney: why??? DX
> Troy: Mum says I have to take him with me because he's my guest
> Courtney: you didn't even invite him...?
> Troy: that's what i said -_-
> Courtney: >:(
> Courtney: mayb it wont be so bad?
> Troy: Remember the remote control incident?
> Courtney: Okay, we're screwed.
> Troy: I'm sorry :(

**Teacher positive** — Troy tells Courtney that his cousin Colin, who is known for creeping people out, is coming to their movie night because Troy's mom insisted. Courtney is shocked and remembers how Colin caused trouble last time. They both agree that they are in trouble.

**Teacher negative** — Courtney is telling Troy that her cousin Colin who is known for being really funny is coming to tomorrow's movie night.

**Source-based assessment.** Base makes the same preference error as Small. Colin belongs to Troy's side of the family, and Courtney describes him negatively. The negative is 21 words versus 43 and keeps the plausible structure of announcing a guest at movie night. That makes this a concrete speaker-attribution failure despite the pair's large likelihood advantage for the negative.

### f957f7ef24f473fea1e781cb01a0ac5e45046951dedbda590c48d4d07ec5cb29 · pair 2

Gap -0.076721 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Jeff: We're almost done I think
> Pat: I'm not sure, they always have some new task
> Kelly: the more tasks, the more money. 
> Kelly: I really don't mind
> Norman: But the job is quite pointless, isn't it
> Kelly: job like job, not everything is pleasant in life
> Jeff: but this task was particularly stupid, i just hope they will accept our group work
> Kelly: why wouldn't they?
> Jeff: dunno

**Teacher positive** — The group is close to completing their task but Pat is unsure, anticipating additional work. Kelly emphasizes the benefit of extra tasks for more pay while Norman questions the point of the job. Jeff sees their current task as pointless and hopes their group work will be accepted, with Kelly expressing confusion as to why it wouldn't.

**Teacher negative** — The group is struggling to complete their task due to Pat's incompetence, causing Kelly to become frustrated. Norman questions the point of the job, while Jeff remains optimistic about their group's work. Kelly doubts their work will be accepted due to their lack of effort.

**Source-based assessment.** Pat worries about more tasks. The source does not blame Pat's ability or effort. Kelly welcomes the extra pay and asks why their work would not be accepted. The negative assigns blame, frustration and doubt that the dialogue does not support. The positive is closer, although describing Jeff's task as pointless echoes Norman's wording. The negative is shorter, 45 words versus 57, and presents a fluent causal story.

### f2d92c015d012346d18ec77f29fecbb3dd770e8666a5b054c69274828ec7745e · pair 1

Gap -0.019693 nats/token. Intended-positive preference 0.0.

**Dialogue**

> Jackson: <file_video>
> Martha: wtf xD
> Mike: god XDDDDD go buck to studying Jackson
> Martha: exactly!!!!!!
> Jackson: fuck studying, I'm not even gonna pass this year xd

**Teacher positive** — Jackson shares a video file, Martha expresses confusion and Mike mocks Jackson for not studying. Both Martha and Mike agree that Jackson should focus on studying. Jackson shows a lack of concern and intends to not pass the year.

**Teacher negative** — Jackson wants to drop out of school and become a professional gamer. Martha is impressed by the video Jackson shared and Mike encourages him to pursue his dream. Jackson agrees and thinks he doesn't need to study anymore.

**Source-based assessment.** Jackson predicts he will not pass. The positive says he intends not to pass, which treats a prediction as a goal. The negative invents a plan to drop out and become a professional gamer. Both candidates have problems, so the intended-positive label is uncertain. At 38 versus 39 words, length is nearly matched. The gap is −0.0197 nats per token, a much narrower preference than in the other examples.
