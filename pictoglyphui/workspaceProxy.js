export const academicApiPattern = '^/api/(auth|catalogue|contributions|reviews)(/|$)';

export const academicProxy = {
    [academicApiPattern]: {target: 'http://127.0.0.1:8089', changeOrigin: false}
};
