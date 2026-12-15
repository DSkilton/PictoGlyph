FROM gradle:8.8-jdk21 AS build
USER root
WORKDIR /workspace
COPY build.gradle settings.gradle ./
COPY src/main ./src/main
RUN gradle --no-daemon stageRuntime

FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build --chown=10001:10001 /workspace/build/stage/ /app/
USER 10001:10001
ENTRYPOINT ["java","-cp","/app/classes:/app/lib/*"]
CMD ["com.pictoglyph.collaboration.CollaborationApplication"]
