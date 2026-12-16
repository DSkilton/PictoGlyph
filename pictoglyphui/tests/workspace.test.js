import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {academicApiPattern, academicProxy} from '../workspaceProxy.js';
import {routeFor} from '../observationProxy.js';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');

test('local academic proxy is restricted to academic namespaces', () => {
    const pattern = new RegExp(academicApiPattern);
    for (const path of ['/api/auth/me','/api/catalogue/observations','/api/contributions/mine','/api/reviews/pending']) {
        assert.ok(pattern.test(path), path);
        assert.equal(routeFor(path), null);
    }
    for (const path of ['/api/observations','/api/observations/1/revisions','/api/admin','/api/authentication','/research/observations']) assert.equal(pattern.test(path), false, path);
    assert.equal(academicProxy[academicApiPattern].target, 'http://127.0.0.1:8089');
    assert.equal(academicProxy[academicApiPattern].changeOrigin, false);
});

test('standalone academic entry and Docker build exclude the private workspace', () => {
    const entry = read('../collaboration/src/main.jsx');
    const docker = read('../Dockerfile.collaboration');
    const ignore = read('../Dockerfile.collaboration.dockerignore');
    assert.match(entry, /import App from '\.\/App\.jsx'/);
    assert.doesNotMatch(entry, /LocalApp|observationProxy/);
    assert.match(docker, /COPY src\/shared \.\/src\/shared/);
    assert.doesNotMatch(docker, /COPY src \.\/src|LocalApp|observationProxy/);
    assert.match(ignore, /!src\/shared\/\*\*/);
    assert.doesNotMatch(ignore, /!src\/\*\*|!observationProxy\.js/);
});
