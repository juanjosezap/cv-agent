-- Fictional sample data for persona "Alex Rivera". Not real people or employers.

insert into role_details (role_id, title, body) values
('acme-data', 'Streaming platform migration',
 'Led the move from nightly batch jobs to a streaming pipeline on Kafka. Cut end-to-end data latency from 24 hours to under 5 minutes and owned the on-call rotation for the platform.'),
('acme-data', 'Data quality framework',
 'Introduced schema contracts and automated data checks between producer and consumer teams, reducing downstream incidents by roughly half.'),
('globex-backend', 'Public billing API',
 'Designed and shipped a versioned REST API for billing, with idempotent writes and a documented deprecation policy.'),
('initech-intern', 'Internal reporting tool',
 'Built a small reporting dashboard used by the support team during a three-month internship.')
on conflict do nothing;

insert into stories (id, title, body, tags) values
('story-outage', 'Recovering from a pipeline outage',
 'A schema change upstream silently broke ingestion for six hours. Alex wrote the incident timeline, backfilled the missing data and added a contract check that blocks incompatible changes.',
 array['incident', 'data', 'ownership']),
('story-k8s-partial', 'Partial fit: Kubernetes',
 'Alex has not run Kubernetes clusters in production. In a side project Alex deployed a small service to a managed cluster and wrote the manifests and Helm chart, and used Docker and ECS daily at work. Closest experience, not a full match.',
 array['kubernetes', 'devops', 'containers']),
('story-mentoring', 'Mentoring a junior engineer',
 'Paired weekly with a new hire for six months, moving them from small fixes to owning a service.',
 array['mentoring', 'leadership'])
on conflict do nothing;

insert into profile_facts (id, topic, tags, body, shareable) values
('fact-location', 'Location', array['location', 'remote'],
 'Based in Springfield and comfortable working remotely across time zones.', true),
('fact-languages', 'Languages', array['languages', 'communication'],
 'English (native) and Spanish (professional).', true),
('fact-stack', 'Preferred stack', array['stack', 'python', 'sql'],
 'Python, SQL, Kafka and PostgreSQL are the daily tools.', true),
('fact-kid', 'Kid''s name', array['family'], 'Pip', false)
on conflict do nothing;

insert into boundaries (topic, keywords, redirect) values
('salary', array['salary', 'compensation', 'pay'],
 'Compensation is best discussed directly. Please book a call with Alex.')
on conflict do nothing;
