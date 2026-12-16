export const academicApiPattern = '^/api/(auth|catalogue|contributions|reviews)(/|$)';

export function academicProxyFor(staging = false) {
    return {
        [academicApiPattern]: {target: staging ? 'http://127.0.0.1:8088' : 'http://127.0.0.1:8089', changeOrigin: false}
    };
}

export const academicProxy = academicProxyFor(process.env.PICTOGLYPH_COLLABORATION_STAGING === '1');
