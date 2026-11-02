package cli

import (
	"flag"
	"fmt"
	"path/filepath"

	"uli/hub/api"
)

// runTester adds, lists and revokes tester keys in the hub directory.
func runTester(env Env, args []string) error {
	fs := flag.NewFlagSet("tester", flag.ContinueOnError)
	dir := fs.String("dir", "", "hub store directory (default ~/.uli/hub)")
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) == 0 {
		return usageError{"want add NAME, list or revoke NAME"}
	}
	if *dir == "" {
		home := env.Getenv("HOME")
		if home == "" {
			return usageError{"no --dir and no HOME"}
		}
		*dir = filepath.Join(home, ".uli", "hub")
	}
	switch verb := pos[0]; {
	case verb == "list" && len(pos) == 1:
		ts, err := api.ListTesters(*dir)
		if err != nil {
			return err
		}
		for _, t := range ts {
			state := ""
			if t.Revoked {
				state = "  revoked"
			}
			fmt.Fprintf(env.Stdout, "%s  %s%s\n", t.Name, t.Created.Format("2006-01-02T15:04:05Z"), state)
		}
	case verb == "add" && len(pos) == 2:
		key, err := api.AddTester(*dir, pos[1])
		if err != nil {
			return err
		}
		fmt.Fprintln(env.Stdout, key)
		fmt.Fprintln(env.Stdout, "This key will not be shown again.")
	case verb == "revoke" && len(pos) == 2:
		if err := api.RevokeTester(*dir, pos[1]); err != nil {
			return err
		}
		fmt.Fprintf(env.Stdout, "revoked %s\n", pos[1])
	default:
		return usageError{"want add NAME, list or revoke NAME"}
	}
	return nil
}
