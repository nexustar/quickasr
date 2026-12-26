/*
 * launcher.c - the CLI of the npm and Python packages: the program itself is in
 * the libquickasr next to it, which the Node addon and Python use too
 */

int quickasr_cli_main(int argc, char **argv);

int main(int argc, char **argv) { return quickasr_cli_main(argc, argv); }
