const observation = {
    id: 1, sourceObservationId: 101, sourceRevision: 1, releaseKey: 'preview-only',
    scriptKey: 'egyptian-hieroglyphic', scriptName: 'Egyptian hieroglyphic', languageName: 'Not recorded',
    symbolCode: 'Example sign', hasImage: false, sourceCitation: 'Fictional interface fixture — not archaeological evidence',
    rightsEvidence: 'Synthetic preview; no source image', sourceSha256: 'Not applicable', cropSha256: 'Not applicable',
    metadataAssertions: [{field: 'material', value: 'Example value', status: 'UNKNOWN', evidence: 'Illustrative only'}]
};

const example = {
    observationId: 1, sourceObservationId: 101, sourceRevision: 1, releaseKey: 'preview-only', revision: 1, version: 0,
    field: 'material', proposedValue: 'Example material', confidence: 'LOW',
    rationale: 'Fictional contribution for inspecting the interface.',
    citations: [{citation: 'Illustrative citation only', locator: null}], reviews: []
};
const specialisms = [{id: 1, name: 'Ancient writing systems'}, {id: 2, name: 'Digital heritage'}];
const profile = {displayName: 'Preview reviewer', institution: 'Unverified demonstration profile', email: 'preview@example.invalid', orcid: null, biography: 'Local interface preview only.'};
const deny = async () => {throw new Error('Read-only development preview. No changes are saved.');};
const copy = value => structuredClone(value);

export function createAcademicPreviewClient() {
    return {
        me: async () => copy({profile, roles: ['ROLE_RESEARCHER', 'ROLE_REVIEWER']}),
        logout: async () => {},
        specialisms: async () => copy(specialisms),
        selected: async () => [],
        catalogue: async ({script, missingField} = {}) => {
            const matches = (!script || script.toLowerCase() === observation.scriptKey) && (!missingField || !observation.metadataAssertions.some(item => item.field === missingField && ['VERIFIED','SOURCE_RECORDED'].includes(item.status) && item.value != null));
            return {releaseId: 1, observations: matches ? [copy(observation)] : [], nextAfterId: null};
        },
        observation: async id => {
            if (String(id) !== '1') throw new Error('Preview observation not found.');
            return copy(observation);
        },
        image: () => null,
        mine: async () => ({contributions: [copy({...example, id: 1, state: 'DRAFT'})], nextAfterId: null}),
        pending: async () => ({contributions: [copy({...example, id: 2, state: 'SUBMITTED'})], nextAfterId: null}),
        login: deny, register: deny, verify: deny, resend: deny, requestReset: deny, reset: deny,
        profile: deny, create: deny, revise: deny, submit: deny, withdraw: deny, review: deny
    };
}
